import json
import numpy as np
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from run import HERE, IT, VIDEO, original, masks, ever, order_index, write, proposals
from core import first_flip


def main():
    set_num_threads(8)
    params=np.load(VIDEO/'source_model.npz'); strata=np.load(VIDEO/'shots/evidence.npz')
    score=lambda dataset:dataset['clean'].astype('d')@params['w']+params['b']
    pool=score(original(9)); monitor=score(original(11))
    src=strata['source_units']; mon=strata['monitor_units']; sampled=strata['segment_draws']
    assert np.array_equal(sampled,np.random.default_rng(94803).integers(len(src),size=200))
    def margin(z):
        m=np.sort(z,axis=1);return m[:,-1]-m[:,-2]
    def amplitude(scores,k):return np.nextafter(np.sort(scores)[k-1]*(1-1e-12),0.)
    frame_scores=margin(pool)[params['draw']]; segment_scores=margin(pool)[src].min(1)[sampled]
    configs={'frame_certified':(frame_scores,order_index(4000,.05,.05)),
             'empirical_5pct':(frame_scores,200),'segment_certified':(segment_scores,order_index(200,.05,.05))}
    s8=score(np.load(IT/'source_matched/cache/session8.npz'));bank8,ids8,_=proposals(s8)
    # For added logits, the rival's bias minus the winner's bias can close their clean margin.
    support=np.stack([(bank8-bank8[:,i,None]).max(0) for i in range(bank8.shape[1])])
    unused=np.ones(len(pool),dtype=bool);unused[params['draw']]=False
    critical=first_flip(pool[unused],support); original_a=amplitude(*configs['frame_certified'])
    target_n=int(ever(masks(pool[unused],original_a*bank8),ids8,unused.sum()).sum())
    configs['source_matched_scalar']=(critical,target_n+1)
    clip=json.loads((HERE/'settings.json').read_text())['unrestricted']; matches=[]
    geos=[];rows=[]; store={}
    for method,(scores,k) in configs.items():
        a=min(clip,amplitude(scores,k))
        s8flip=ever(masks(pool[unused],a*bank8),ids8,unused.sum())
        matches.append(dict(method=method,amplitude=a,s8_frames=len(s8),unused_source9=int(unused.sum()),
                            s8_ever_n=int(s8flip.sum()),s8_ever_pct=100*s8flip.mean(),matching_target_n=target_n))
        if method=='source_matched_scalar':assert int(s8flip.sum())==target_n
        for split,source,units in [('declared_s9',pool,src),('transfer_s11',monitor,mon)]:
            risky=margin(source)<=a
            geos.append(dict(method=method,sample_size=len(scores),rank=k,amplitude=a,population=split,
                 frames=len(source),frame_envelope_n=int(risky.sum()),frame_envelope_pct=100*risky.mean(),
                 segments=len(units),segment_envelope_n=int(risky[units].any(1).sum()),segment_envelope_pct=100*risky[units].any(1).mean()))
        for s in (3,7,10):
            data=original(s);z=score(data); hist=np.load(HERE/f'session{s}.npz');bank,ids=hist['histograms'],hist['proposal_ids']
            packed=masks(monitor,bank*a); changed=ever(packed,ids,len(monitor)); assert not np.any(changed&(margin(monitor)>a))
            pred=(z+bank[ids]*a).argmax(1)
            if method=='frame_certified':assert np.array_equal(pred,hist['simplex_pred'])
            y=data['object']-1; correct=pred==y;fro=z.argmax(1)==y
            rows.append(dict(method=method,session=s,correct=int(correct.sum()),frames=len(y),top1=100*correct.mean(),
                     gained=int((correct&~fro).sum()),lost=int((~correct&fro).sum()),ever_pct=100*changed.mean(),
                     shot_ever_pct=100*changed[mon].any(1).mean()))
            store[f'{method}_{s}_pred']=pred.astype('u1');store[f'{method}_{s}_monitor_flipmask']=np.packbits(changed)
    write('secondary_geometry.csv',geos);write('secondary_sessions.csv',rows);write('secondary_source_match.csv',matches);np.savez_compressed(HERE/'secondary.npz',**store)
    for method in configs:
        r=[x for x in rows if x['method']==method];print(method,sum(x['correct'] for x in r),
            100*sum(x['correct'] for x in r)/44972,np.mean([x['ever_pct'] for x in r]),np.mean([x['shot_ever_pct'] for x in r]))


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
