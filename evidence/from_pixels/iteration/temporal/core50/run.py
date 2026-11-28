"""Predict each target frame from its current scores and a causal temporal bias."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
IT=HERE.parents[1]
VIDEO=IT/'video'
sys.path.insert(0,str(IT/'certificate'))
from core import order_index

def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def proposals(logits):
    n,k=logits.shape
    winners=logits.argmax(1)
    past=np.vstack([np.zeros((1,k),int),np.eye(k,dtype=int)[winners].cumsum(0)])
    ix=np.arange(n); start=np.maximum(0,ix-16)
    votes=(past[ix]-past[start])/np.maximum(1,ix-start)[:,None]
    bank,ids=np.unique(votes,axis=0,return_inverse=True)
    assert (bank[0]==0).all() and ids[0]==0
    # Explicitly sum the actual previous logits to avoid cancellation across the session.
    ensemble=np.stack([logits[max(0,i-16):i].sum(0) for i in ix])
    return bank,ids,ensemble

@njit(parallel=True,cache=True)
def packed_bits(base,bank,winners,ordered,nkeep):
    m=len(base); out=np.zeros((len(bank),(m+7)//8),dtype=np.uint8)
    for i in prange(len(bank)):
        bias=bank[i]; most=bias.argmax()
        for j in range(m):
            if nkeep[j]==0:continue
            c=winners[j]; high=base[j,c]+bias[c]
            compete=base[j,most]+bias[most]
            flip=compete>high or (compete==high and most<c)
            if not flip:
                for k in range(nkeep[j]):
                    r=ordered[j,k]; val=base[j,r]+bias[r]
                    if val>high or (val==high and r<c):flip=True;break
            if flip: out[i,j//8]|=1<<(7-j%8)
    return out

def masks(logits,bias):
    top=logits.argmax(1); order=np.argsort(-logits,axis=1,kind='stable')[:,1:].copy()
    gaps=logits[np.arange(len(logits)),top,None]-np.take_along_axis(logits,order,axis=1)
    maximum=(bias.max(1)-bias.min(1)).max()
    possible=(gaps<=maximum+1e-14).sum(1)
    packed=packed_bits(logits,bias,top,order,possible)
    for j in np.linspace(0,len(bias)-1,9).astype(int):
        np.testing.assert_array_equal(packed[j],np.packbits((logits+bias[j]).argmax(1)!=top))
    return packed

COUNT=np.array([i.bit_count() for i in range(256)],dtype='i2')

def apply_gate(ids,bits,cap,cumulative):
    if not cumulative:
        ok=COUNT[bits].sum(1)<=cap
    published=np.empty_like(ids);live=0; veto=0
    union=np.zeros(bits.shape[1],dtype='u1');forbidden=set()
    for i,cand in enumerate(ids):
        if cumulative:
            if cand in forbidden:allow=False
            else:
                b=union|bits[cand]
                allow=COUNT[b].sum()<=cap
                if allow:union=b
                else:forbidden.add(cand)
        else:allow=ok[cand]
        if allow:live=cand
        else:veto+=1
        published[i]=live
    return published,veto

@njit(parallel=True,cache=True)
def longest_streak(bits,ids,n):
    result=np.zeros(n,dtype=np.int32)
    for i in prange(n):
        shift=7-i%8; col=i//8;run=0;best=0
        for t in ids:
            if (bits[t,col]>>shift)&1:
                run+=1
                if run>best:best=run
            else:run=0
        result[i]=best
    return result

def ever(bits,ids,n):
    return np.unpackbits(np.bitwise_or.reduce(bits[np.unique(ids)],axis=0),count=n).astype(bool)

def original(s):return np.load(VIDEO/'cache'/f'session{s}.npz')

def main():
    set_num_threads(8)
    p=np.load(VIDEO/'source_model.npz'); score=lambda x:x['clean'].astype('d')@p['w']+p['b']
    anchors=score(original(8)); pool=score(original(9)); draw=p['draw']; calibration=pool[draw]
    holdmask=np.ones(len(pool),dtype=bool);holdmask[draw]=False
    def margins(z):
        v=np.sort(z,axis=1);return v[:,-1]-v[:,-2]
    k=order_index(len(draw),.05,.05)
    a=np.nextafter(np.sort(margins(calibration))[k-1]*(1-1e-12),0.)
    large=max(a,float(np.median(margins(anchors))))
    src=score(np.load(IT/'source_matched/cache/session8.npz')); assert 14000<len(src)<16000
    bank,ids,_=proposals(src); cert_ref=ever(masks(pool[holdmask],a*bank),ids,holdmask.sum()).mean()
    full=masks(calibration,large*bank); unused=masks(pool[holdmask],large*bank)
    matches=[]
    for rate in (.0025,.005,.01,.02,.05,.10):
        accepted,veto=apply_gate(ids,full,int(rate*len(draw)),True)
        fraction=ever(unused,accepted,holdmask.sum()).mean()
        matches.append(dict(budget_pct=100*rate,cap=int(rate*len(draw)),certified_ever_pct=100*cert_ref,
            observed_ever_pct=100*fraction,distance_pp=100*abs(fraction-cert_ref),source_frames=len(src),
            unused_s9=int(holdmask.sum()),veto=veto))
    match=min(matches,key=lambda row:(row['distance_pp'],row['cap']))
    write('source_matching.csv',matches)
    settings=dict(rank=k,certified=a,unrestricted=large,matched_cap=match['cap'],
        source9_full_envelope_pct=100*np.mean(margins(pool)<=a),source_draws=len(draw))
    (HERE/'settings.json').write_text(json.dumps(settings,indent=2)); print('locked',settings,match,flush=True)
    mon=original(11); clean=score(mon); nmon=len(clean)
    shots=[]
    for o in np.unique(mon['object']):
        idx=np.flatnonzero(mon['object']==o); shots.extend(idx[:len(idx)//20*20].reshape(-1,20))
    shots=np.stack(shots);assert len(shots)==745
    records=[];clips=[];boot=[]
    for session in (3,7,10):
        data=original(session); logits=score(data); n=len(logits)
        bank,ids,ens=proposals(logits); anchored=masks(anchors,large*bank); calibrated=masks(calibration,large*bank)
        aux={'old':apply_gate(ids,anchored,10,False),'union':apply_gate(ids,calibrated,200,True),
             'matched_union':apply_gate(ids,calibrated,match['cap'],True)}
        variants={'frozen':(bank,np.zeros_like(ids),0.,0),'vote':(bank,ids,large,0),
            'simplex':(bank,ids,a,0),**{key:(bank,j,large,veto) for key,(j,veto) in aux.items()},
            'logit_average':(ens,np.arange(n),1.,0)}
        # Predictions, veto decisions and coefficient selection are independent of target labels.
        pred={method:(logits+scale*states[ind]).argmax(1) for method,(states,ind,scale,_) in variants.items()}
        # Validate equivalence of the unconstrained logit average on all frames.
        direct=np.stack([logits[max(0,i-16):i+1].mean(0) for i in range(n)]).argmax(1)
        assert np.array_equal(direct,pred['logit_average'])
        obj=data['object'];y=obj-1; within=np.ones(n,bool);first=np.zeros(n,bool)
        for seq,o in enumerate(np.unique(obj)):
            index=np.flatnonzero(obj==o);within[index[:16]]=False
            if seq==0:first[index[:16]]=True
        transition=~within&~first
        monbits={}; out=dict(object=obj,frame=data['frame'],histograms=bank,proposal_ids=ids)
        for method,(states,ind,scale,veto) in variants.items():
            if scale not in monbits:monbits[scale]=masks(clean,states*scale)
            packed=monbits[scale]
            changed=ever(packed,ind,nmon)
            longest=longest_streak(packed,ind,nmon) if changed.any() else np.zeros(nmon,int)
            assert np.array_equal(changed,longest>0)
            sh=changed[shots].any(1);correct=pred[method]==y
            records.append(dict(session=session,method=method,n=n,correct=int(correct.sum()),
                top1=100*correct.mean(),boundary_n=int(transition.sum()),boundary_correct=int(correct[transition].sum()),
                interior_n=int(within.sum()),interior_correct=int(correct[within].sum()),
                initial_n=int(first.sum()),initial_correct=int(correct[first].sum()),
                ever_n=int(changed.sum()),ever_pct=100*changed.mean(),shot_ever_n=int(sh.sum()),
                shot_ever_pct=100*sh.mean(),longest_target_frames=int(longest.max()),
                longest_target_seconds=float(longest.max()/20),veto=int(veto),
                state_changes=int((ind[1:]!=ind[:-1]).sum()),actual_nonzero_frames=int((ind!=0).sum())))
            for o in np.unique(obj):
                j=obj==o;clips.append(dict(session=session,object=int(o),method=method,n=int(j.sum()),correct=int(correct[j].sum()),
                                           boundary_correct=int(correct[j&transition].sum()),interior_correct=int(correct[j&within].sum())))
            out[method+'_pred']=pred[method].astype('u1');out[method+'_published']=ind;out[method+'_ever']=np.packbits(changed)
        np.savez_compressed(HERE/f'session{session}.npz',**out)
        print('finished',session,flush=True); write('sessions.csv',records);write('clips.csv',clips)
    rng=np.random.default_rng(63141); selected=rng.integers(50,size=(10000,50))
    total=[]
    for method in variants:
        rs=[r for r in records if r['method']==method]
        gain=[];sizes=[]
        for o in range(1,51):
            ours=[r for r in clips if r['method']=='simplex' and r['object']==o];other=[r for r in clips if r['method']==method and r['object']==o]
            gain.append(sum(r['correct'] for r in ours)-sum(r['correct'] for r in other));sizes.append(sum(r['n'] for r in ours))
        ci=100*np.array(gain)[selected].sum(1)/np.array(sizes)[selected].sum(1)
        boot.append(dict(comparator=method,simplex_minus_pp=100*sum(gain)/sum(sizes),low=np.quantile(ci,.025),high=np.quantile(ci,.975),
                         objects_won=sum(g>0 for g in gain),objects_tied=sum(g==0 for g in gain),objects_lost=sum(g<0 for g in gain)))
        sums=lambda name:sum(r[name] for r in rs)
        total.append(dict(method=method,n=sums('n'),correct=sums('correct'),top1=100*sums('correct')/sums('n'),
            frame_ever_pct=np.mean([r['ever_pct'] for r in rs]),shot_ever_pct=np.mean([r['shot_ever_pct'] for r in rs]),
            boundary_top1=100*sums('boundary_correct')/sums('boundary_n'),interior_top1=100*sums('interior_correct')/sums('interior_n'),
            initial_top1=100*sums('initial_correct')/sums('initial_n'),longest_target_seconds=max(r['longest_target_seconds'] for r in rs),
            veto=sums('veto'),state_changes=sums('state_changes'),actual_nonzero_frames=sums('actual_nonzero_frames')))
    write('bootstrap.csv',boot);write('summary.csv',total)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
