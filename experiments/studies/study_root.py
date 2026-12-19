"""Matched final PACE-4, with or without the shared anchor. Frozen per-candidate state, real device/host archive."""
import json,random,statistics,time,sys
from pathlib import Path
import numpy as np
import torch
import breadth_trial as bt
from breadth_trial import B,T,Study,writejson,digest
from full_axis import capture,reset_from
from abl2026_timer import stamp
from rootfree_codec import PaceCross as Rootfree
from pace_dasc import HeadArchive
R=Path(__file__).resolve().parent
def load(name):return json.loads((R/name).read_text())
PHASES={'base':('pacex','noroot'),'dasc':('noroot','dasc_nr')}
footprints=set()
def canonical(st,ls):
    owners=[None]*B
    mapping=ls[0]['mapping'].cpu().tolist()
    for i,c in enumerate(mapping):owners[c]=T['row_owner'][i]
    assert sorted(owners)==list(range(B))
    assert all(torch.equal(s['mapping'],ls[0]['mapping']) and torch.equal(st.ctrl.pace.pool[i,B]['mapping'],ls[0]['mapping']) for i,s in enumerate(ls))
    return owners
def dense(c,s):
    q=torch.stack((c&15,c>>4),-1).flatten(-2)
    return (q.float()-8)*s.float().repeat_interleave(64,-1)
def error(st,before):
    e=torch.zeros(2,device='cuda',dtype=torch.float64)
    for i,(c,s) in enumerate(before):
        v=st.ctrl.pace.pool[i,B]['v']
        for h in range(0,48,8):
            loc=(slice(None),slice(h,h+8))
            x=dense(c[loc],s[loc]);y=dense(v['S'][1:][loc],v['SC'][1:][loc])
            e[0]+=(y-x).double().square().sum();e[1]+=x.double().square().sum()
    return (e[0]/e[1]).sqrt().item()
def acc(row):
    a=row['answer'];return sum(y==a['gold'] for y in a['pred'])/B
def top(row):return (np.array(row['pred'])==np.array(row['reference'])).mean()
def run_one(st,item,p,bank,tag,mode,rep,frozen):
    fixed=mode=='fixed8'
    end=p+8 if fixed else p+32+len(st.read.delim)+1
    ids=st.start(item['index'],'pace',end,bank['paths'])
    if not fixed:st.read.start(item,p+32)
    for i in range(1,p+1):out=st.step('pace',i)
    assigned={o.request_id:list(o.outputs[0].token_ids) for o in out}
    pref=[assigned[k] for k in ids];assert all(v==bank['paths'][i][:p] for i,v in enumerate(pref))
    pc=st.ctrl.pace;pc.check_tick(p);ls=st.obs.current(B)
    st.arc.setup_at(st.aux,st.obs,ls,p)
    order=canonical(st,ls)
    if not frozen:frozen.update(capture(st,ls,order))
    reset_from(st,ls,order,frozen)
    before=[(pc.pool[i,B]['v']['S'][1:].clone(),pc.pool[i,B]['v']['SC'][1:].clone()) for i in range(48)] if fixed else None
    torch.cuda.synchronize()
    baseline_mem=torch.cuda.memory_allocated()
    requested0=torch.cuda.memory_stats().get('requested_bytes.all.allocated',0)
    held=[s['root'].clone() for s in ls] if tag=='pacex' else []
    rootbytes=sum(v.untyped_storage().nbytes() for v in held)
    alloc_delta=torch.cuda.memory_allocated()-baseline_mem
    requested=torch.cuda.memory_stats().get('requested_bytes.all.allocated',0)-requested0
    assert rootbytes==(72*2**20 if tag=='pacex' else 0),(tag,rootbytes,alloc_delta,requested)
    if not held:assert requested==0,(tag,requested)
    if (tag,p) not in footprints:
        print('ROOT_FOOTPRINT',tag,p,rootbytes,alloc_delta,requested,flush=True);footprints.add((tag,p))
    # Only these records and retained payloads are accessible to the codec. Observer state belongs to paired replay.
    stage=[dict(state=s['state'],saved=s['saved'],root=held[i] if held else None) for i,s in enumerate(ls)]
    arch=st.arc;codec=arch.pc if tag=='pacex' else st.free if tag=='noroot' else st.dasc
    side=arch.side
    a=stamp();size=codec.save(stage,side) if tag!='dasc_nr' else codec.save(side);b=stamp()
    arch.packed.wipe(ls,side,B,0);side.move(True)
    if fixed:T['score_after']=p
    else:T['bank']=None
    c=stamp()
    if tag=='dasc_nr':codec.restore(side)
    else:codec.restore(stage,side,B,0,0)
    if fixed:
        stamp();err=error(st,before);del before
    st.step('pace',p+1);d=stamp()
    for i in range(p+2,end+1):out=st.step('pace',i)
    rr=dict(j=item['index'],id=item['id'],suite=item['suite'],p=p,tag=tag,mode=mode,rep=rep,prefix=digest(pref),bytes=size,root=rootbytes,allocated_root=alloc_delta,requested_root=requested,pending=p%8)
    if fixed:
        pred=T['top'];ref=bank['reference'][str(p)]
        assert np.shape(pred)==np.shape(ref)==(32,8)
        rr.update(pred=pred,reference=ref,error=err)
    else:
        ans=st.read.finish(B);rr.update(answer=ans,save=(b-a)*1000,restore=(d-c)*1000,pause=((b-a)+(d-c))*1000)
    st.end();return rr

def compare(rows,p):
    a,b='pacex','noroot'
    def group(tag,mode,metric,rep):
        v=[r for r in rows if r['p']==p and r['tag']==tag and r['mode']==mode and (r['rep']==rep or rep is None)]
        return float(np.mean([metric(r) for r in v]))
    dt=100*(group(b,'free',lambda r:r['pause'],None)/group(a,'free',lambda r:r['pause'],None)-1)
    dq=100*(group(b,'fixed8',top,0)-group(a,'fixed8',top,0))
    da=100*(group(b,'free',acc,0)-group(a,'free',acc,0))
    space=100*(1-group(b,'free',lambda r:r['bytes']+r['root'],0)/group(a,'free',lambda r:r['bytes']+r['root'],0))
    return dict(percent_slower=dt,concordance_pp=dq,accuracy_pp=da,storage_saved_pct=space,passed=bool(dt<=3 and dq>=-1 and da>=-2 and (space>=5 or dt<=-3)))
def phase(st,items,name,points):
    tags=PHASES[name];file=R/(name+'_rows.json');rows=json.loads(file.read_text()) if file.exists() else []
    for p in points:
        sample=[i for i in items if p==81 or i['rank']<2];random.Random(3782+p).shuffle(sample)
        # Warm all arms and pulse I/O paths on equal inputs before measuring.
        it=sample[0];bank=st.source(it);fixed={}
        for tag in tags:run_one(st,it,p,bank,tag,'free',0,fixed)
        del fixed
        for it in sample:
            frozen={};bank=st.source(it);j=it['index']
            order=list(tags);random.Random(j*763+18+p).shuffle(order)
            for mode,rep,seq in [('free',0,order),('free',1,order[::-1]),('fixed8',0,order)]:
                for tag in seq:
                    if any((r['j'],r['p'],r['tag'],r['mode'],r['rep'])==(j,p,tag,mode,rep) for r in rows):continue
                    rr=run_one(st,it,p,bank,tag,mode,rep,frozen)
                    rows.append(rr);writejson(file,rows)
            print('COMPLETED',name,p,j,len(rows),flush=True)
            del frozen
    return rows
@torch.inference_mode()
def main():
    items=[i for i in load('breadth_questions.json') if i['rank']<4];assert len(items)==12
    st=Study(items);st.free=Rootfree(st.arc)
    rows=phase(st,items,'base',[81,513]);assert len(rows)==108
    decision={p:compare(rows,p) for p in (81,513)}
    writejson(R/'decision.json',decision);print('DECISION',decision,flush=True)
    points=[p for p,v in decision.items() if v['passed']]
    if points:
        pc=st.ctrl.pace;pc.prepare_tail(1)
        mask=load('matched_config.json');budget=st.arc.pc.t.pack_size()+pc.tail_width*B*48
        assert budget==mask['budget']
        h=torch.tensor(load('dasc_masks.json')['horizons'],dtype=torch.float64)
        st.dasc=HeadArchive(st.arc,budget,h);assert st.dasc.info['mask']==mask['mask'] and st.dasc.n==1119
        st.dasc.tile,st.dasc.chunk=mask['cfg']
        writejson(R/'dasc_budget.json',st.dasc.info)
        extra=phase(st,items,'dasc',points)
        assert len(extra)==sum(72 if p==81 else 36 for p in points)
    print('ROOT_STUDY_DONE',points,flush=True)
if __name__=='__main__':main()
