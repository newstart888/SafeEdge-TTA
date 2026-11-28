"""Fit from training sessions. Produce and store all target decisions before scoring them."""
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'certificate'))
sys.path.insert(0,str(HERE.parent/'certificate_baselines'))
from core import fit_bounds
from retention import retention_metrics


def save_csv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def load(s):return np.load(HERE/'cache'/f'session{s}.npz')


def head_geometry():
    train=[load(s) for s in (1,2,4,5)]
    x=np.concatenate([p['clean'] for p in train]).astype('d');y=np.concatenate([p['object'] for p in train])-1
    mu=x.mean(0); z=x-mu; targets=np.eye(50)[y]
    w=np.linalg.solve(z.T@z+.1*np.eye(z.shape[1]),z.T@targets)
    bias=targets.mean(0)-mu@w
    shape=load(6); clean=shape['clean']
    delta=np.stack([shape[s]-clean for s in ('dim','motion','warm','grain')]).astype('d')
    stacked=delta.reshape(-1,delta.shape[-1]); _, vec=np.linalg.eigh(stacked.T@stacked)
    U=vec[:,-1:-9:-1].copy(); U*=np.sign(U[np.abs(U).argmax(0),np.arange(8)])
    means=np.stack([z[y==k].mean(0) for k in range(50)],axis=1)
    c,s,_=np.linalg.svd(means,full_matrices=False)
    c=c[:,s>s[0]*max(means.shape)*np.finfo(float).eps]
    d=U-c@(c.T@U); A=d@np.linalg.inv(d.T@d)
    np.testing.assert_allclose(A.T@U,np.eye(8),atol=1e-8)
    B=U.T@w
    population=load(9)
    pool=population['clean'].astype('d')@w+bias
    pool_y=population['object']-1
    take=np.random.default_rng(184130).integers(len(pool),size=4000)
    cal=pool[take]; limits=fit_bounds(B,cal,delta.mean(1)@U)
    with tempfile.NamedTemporaryFile(dir=HERE,suffix='.npz',delete=False) as checkpoint:
        np.savez_compressed(checkpoint,mu=mu,w=w,b=bias,U=U,A=A,B=B,draw=take,shifts=delta.mean(1)@U)
    os.replace(checkpoint.name,HERE/'source_model.npz')
    return mu,w,bias,A,B,limits,cal,pool,pool_y,take


def source_fit():
    mu,w,bias,A,B,limits,cal,pool,pool_y,take=head_geometry()
    hold=load(11); monitor=hold['clean'].astype('d')@w+bias; my=hold['object']-1
    anchors=load(8)['clean'].astype('d')@w+bias
    assert len(anchors)==200
    geos=[]
    for name in ('box','ball'):
        lim=limits[name]
        geos.append(dict(method=name,rank=lim.rank,radius=lim.radius,cal_draws=len(cal),unique_draws=len(np.unique(take)),
            source_pool_size=len(pool),source_envelope_n=int(lim.envelope(pool).sum()),source_envelope_pct=100*lim.envelope(pool).mean(),
            monitor_size=len(monitor),monitor_envelope_n=int(lim.envelope(monitor).sum()),
            monitor_envelope_pct=100*lim.envelope(monitor).mean(),lo=json.dumps(lim.lo_int.tolist()),hi=json.dumps(lim.hi_int.tolist())))
    save_csv('geometry.csv',geos)
    return mu,w,bias,A,B,limits,cal,anchors,monitor,my,pool,pool_y,take


def replay(method, fit, audit, limit, B, banks):
    state=np.zeros(8,dtype='i8'); states=[state]; decisions=[]
    anchors,cal=banks
    bank=cal if method=='union' else anchors
    top=bank.argmax(1); mismatch_history=np.zeros(len(bank),dtype=bool)
    for f,h in zip(fit,audit):
        cand=np.rint((state+f)/2).astype('i8')
        if limit is not None:cand=limit.clip(cand)
        choices=np.stack([state,np.zeros_like(state),cand]); cost=((choices-h)**2).sum(1)
        action=int(cost.argmin()) if method!='frozen' else 0
        if action==2 and method in ('old','union'):
            changed=(bank-(cand/4096)@B).argmax(1)!=top
            admitted=changed|mismatch_history if method=='union' else changed
            if admitted.sum()>len(bank)//20:action=int(cost[:2].argmin())
            elif method=='union':mismatch_history=admitted
        state=choices[action]; decisions.append(action); states.append(state)
    return np.stack(states),np.array(decisions)


def main():
    mu,w,b,A,B,limits,cal,anchors,monitor,my,pool,pool_y,take=source_fit()
    rows=[];clips=[]
    methods=['frozen','old','box','ball','union','uncapped']
    for session in (3,7,10):
        data=load(session); z=data['clean'].astype('d'); n=len(z); nb=n//64
        coords=((z[:nb*64]-mu)@A).reshape(nb,2,32,-1).mean(2)
        fit,audit=np.rint(coords*4096).clip(-32768,32767).astype('i8').transpose(1,0,2)
        outputs={};snapshots={}; scores=z@w+b
        for method in methods:
            st,act=replay(method,fit,audit,limits.get(method),B,(anchors,cal))
            offsets=-(st/4096)@B
            pred=(scores+offsets[np.arange(n)//64]).argmax(1)
            outputs[method]=pred; snapshots[method]=(st,act,offsets)
        # Only the scorer accesses the test class IDs.
        y=data['object']-1
        orig=outputs['frozen']; pkg=dict(object=data['object'],frame=data['frame'])
        for method,pred in outputs.items():
            st,act,offsets=snapshots[method]
            metrics,mask=retention_metrics(monitor,my,offsets)
            popmetrics,popmask=retention_metrics(pool,pool_y,offsets)
            sampled_ever=int(popmask[take].sum())
            if method=='union':assert sampled_ever<=len(take)//20
            if method in limits:assert not (mask & ~limits[method].envelope(monitor)).any()
            if n%64:
                # The final valid state also services the short trailing batch.
                assert np.array_equal(pred[nb*64:],(scores[nb*64:]+offsets[-1]).argmax(1))
            correct=pred==y
            rows.append(dict(session=session,method=method,n=n,batches=nb,correct=int(correct.sum()),top1=100*correct.mean(),
                 changed=int((pred!=orig).sum()),commits=int((act==2).sum()),resets=int((act==1).sum()),
                 unique_states=len(np.unique(st,axis=0)),monitor_n=len(monitor),ever_n=int(mask.sum()),ever_pct=metrics['ever_pct'],
                 max_state_pct=metrics['max_state_pct'],source_top1_frozen=metrics['frozen_source_top1'],
                 pool_n=len(pool),pool_ever_pct=popmetrics['ever_pct'],calibration_ever_count=sampled_ever))
            pkg.update({method+'_pred':pred.astype('u1'),method+'_states':st.astype('i2'),method+'_actions':act.astype('u1'),method+'_monitor_mask':np.packbits(mask)})
            for obj in range(50):
                select=y==obj
                clips.append(dict(session=session,object=obj+1,method=method,frames=int(select.sum()),
                    correct=int(correct[select].sum()),top1=100*correct[select].mean(),
                    gained=int((correct[select]&(orig[select]!=obj)).sum()),lost=int((~correct[select]&(orig[select]==obj)).sum())))
        np.savez_compressed(HERE/f'target_session{session}.npz',**pkg)
        print('verified session',session,n,flush=True)
    save_csv('sessions.csv',rows);save_csv('clips.csv',clips)
    summary=[]
    for method in methods:
        r=[a for a in rows if a['method']==method];c=[a for a in clips if a['method']==method]
        n=sum(a['n'] for a in r); correct=sum(a['correct'] for a in r)
        summary.append(dict(method=method,frames=n,correct=correct,top1=100*correct/n,
             clip_macro_top1=np.mean([a['top1'] for a in c]),source_ever_mean_pct=np.mean([a['ever_pct'] for a in r]),
             source_ever_max_pct=max(a['ever_pct'] for a in r),pool_ever_mean_pct=np.mean([a['pool_ever_pct'] for a in r]),
             commits=sum(a['commits'] for a in r),
             target_disagreements=sum(a['changed'] for a in r),wins_vs_frozen=sum(a['gained']>a['lost'] for a in c),
             ties_vs_frozen=sum(a['gained']==a['lost'] for a in c),losses_vs_frozen=sum(a['gained']<a['lost'] for a in c)))
    save_csv('summary.csv',summary)
    for row in summary:print(row,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=3):main()
