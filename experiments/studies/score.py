"""Published metrics; prompts are the independent unit."""
import json,collections
from pathlib import Path
import numpy as np

def per(r):
    if r['mode']=='fixed8':
        ref=np.asarray(r['reference']);pred=np.asarray(r['pred']);assert pred.shape==ref.shape==(32,8)
        return {'top1':100*np.equal(ref,pred).mean()}
    q=r['answer'];x=np.array(q['pred']);assert len(x)==32
    return dict(accuracy=100*np.equal(x,q['gold']).mean(),vote=float(np.bincount(x).argmax()==q['gold']),
        pause=r['pause_ms'],save=r['save_ms'],restore=r['restore_ms'],host=r['archive_bytes']/2**20,total=(r['archive_bytes']+r['root_bytes'])/2**20)
def collate(rows):
    ix={};hashes={};truth={}
    for r in rows:
        key=r['pause'],r['tag'],r['j'];out=ix.setdefault(key,{})
        vals=per(r);assert set(out).isdisjoint(vals)
        out.update(vals);k=(r['pause'],r['j']);assert hashes.setdefault(k,r['prefix_sha'])==r['prefix_sha']
        if r['mode']=='fixed8':assert truth.setdefault(k,r['reference'])==r['reference']
    return ix
def means(rows,p):
    ix=collate(rows);out={}
    for tag in sorted({t for n,t,j in ix if n==p}):
        vals=[v for (n,t,j),v in ix.items() if (n,t)==(p,tag)]
        assert all(set(v)==set(vals[0]) for v in vals)
        out[tag]={k:float(np.mean([v[k] for v in vals])) for k in vals[0]}
        out[tag]['votes']=int(sum(v['vote'] for v in vals));out[tag]['n']=len(vals)
    return out
def choose(rows):
    assert len(rows)==72
    a=means(rows,81);ref=a['pacex'];assert all(v['n']==3 for v in a.values())
    groups=[('pure',['plain8','mix8','trim8','mixtrim']),('triple',['triple6','triplemix'])]
    valid={};winners=[]
    for group,names in groups:
        eligible=[]
        for name in names:
            v=a[name];cut=1-v['total']/ref['total'];speed=1-v['pause']/ref['pause']
            quality=v['top1']>=ref['top1']-1 and v['accuracy']>=ref['accuracy']-3
            keep=quality and ((cut>=.05 and speed>=-.03) or (speed>=.03 and cut>=0))
            valid[name]=dict(qualifies=bool(keep),top1_pp=v['top1']-ref['top1'],acc_pp=v['accuracy']-ref['accuracy'],speed_pct=100*speed,space_pct=100*cut)
            if keep:eligible.append(name)
        if eligible:winners.append(max(eligible,key=lambda n:(a[n]['top1'],-a[n]['pause'])))
    z=max(['z25','z2r'],key=lambda n:(a[n]['top1'],-a[n]['pause']))
    return dict(selected=winners,baselines=['dsq2',z],audit=valid,means=a)
