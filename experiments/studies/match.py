"""Paired PACE NR versus cross-branch archive on fixed Qwen trajectories."""
import os
import json
import random
import statistics
import time
import torch
from breadth_trial import Study, MultiLengthArchive, B, R, T, BANKS, writejson
from pace_dasc import HeadArchive, weight_horizons
from abl2026_timer import stamp


class Matched(MultiLengthArchive):
    def __init__(self,ctrl):
        super().__init__(ctrl)
        self.ctl.pace.prepare_tail(1)
        self.formats={}
        pace=ctrl.pace
        _,nl,_=pace.big.shape
        h,ids=weight_horizons(pace.layout.HV,nl)
        folded=self.pc.t.pack_size()+pace.tail_width*B*nl
        root=nl*pace.layout.HV*128*128*2
        for tag,budget in [('dasc_total',folded+root),('dasc_host',folded)]:
            self.formats[tag]=HeadArchive(self,budget,h)
        writejson(R/'masks.json',dict(layers=ids,root_bytes=root,**{tag:q.info for tag,q in self.formats.items()}))
    def save(self,tag,layers):
        if tag in self.formats:return self.formats[tag].save(self.side)
        return super().save(tag,layers)
    def restore(self,tag,layers,keep,slot,row):
        if tag in self.formats:
            assert (keep,slot,row)==(B,0,0)
            return self.formats[tag].restore(self.side)
        return super().restore(tag,layers,keep,slot,row)


def gate(study,dev):
    p=81
    ids=study.start(dev['index'],'pace',p+1,None,seed_offset=5500)
    for n in range(1,p+1): study.step('pace',n)
    a=study.arc;pace=a.ctl.pace
    pace.check_tick(p);layers=study.obs.current(B)
    a.setup_at(study.aux,study.obs,layers,p)
    snap=pace.big.clone()
    a.side.move(False);private=a.side.raw.clone()
    allslots=torch.arange(1,B+1,device='cuda',dtype=torch.int64)
    proof={}
    perf={}
    for tag,dasc in a.formats.items():
        pace.big.copy_(snap);a.side.raw.copy_(private);a.side.move(True);stamp()
        a.save(tag,layers);stamp()
        a.packed.wipe(layers,a.side,B,0);a.side.move(True);stamp()
        a.restore(tag,layers,B,0,0);stamp()
        a.side.move(False)
        assert torch.equal(a.side.raw,private),tag
        kept_nonzero=0;removed_nonzero=0
        for l in range(len(layers)):
            v=pace.layout.views(snap[:,l,:])
            w=pace.layout.views(pace.big[:,l,:])
            mask=dasc.mask[l]
            # Exact native-operator state, including the unmerged update, for all candidates.
            for slots in allslots.split(4):
                orig=pace.layout.read(v,slots);test=pace.layout.read(w,slots)
                assert torch.isfinite(orig).all()
                target=torch.where(mask[None,:,None,None],orig,0.)
                assert torch.equal(test,target),(tag,l,int(slots[0]),(test-target).abs().max().item())
                if bool(mask.any()):kept_nonzero+=int((orig[:,mask]!=0).any())
                if bool((~mask).any()):removed_nonzero+=int((orig[:,~mask]!=0).any())
        assert kept_nonzero and removed_nonzero
        assert all((pace.pool[l,B]['v']['NPTR'][1:]==1).all() for l in range(len(layers)))
        proof[tag]=dict(layers=len(layers),candidates=B,pending=1,selected=dasc.n,unchanged_retained=True,exact_zero_omitted=True,private_exact=True)
        print('SEMANTICS_OK',tag,proof[tag],flush=True)
        # Choose transport/kernel sizes from one held-out question, with no answer scores.
        configs=[(1024,8),(2048,8),(4096,8),(2048,32)]
        samples={str(cfg):[] for cfg in configs}
        for rep in range(4):
            order=configs.copy();random.Random(3220+rep).shuffle(order)
            for cfg in order:
                dasc.tile,dasc.chunk=cfg
                pace.big.copy_(snap);stamp()
                start=stamp();dasc.save(a.side);stamp();dasc.restore(a.side);end=stamp()
                if rep:samples[str(cfg)].append(1000*(end-start))
        best=min(configs,key=lambda c:statistics.median(samples[str(c)]))
        dasc.tile,dasc.chunk=best;perf[tag]=dict(selected=best,samples=samples)
    pace.big.copy_(snap);a.side.raw.copy_(private);a.side.move(True);stamp()
    study.step('pace',p+1);study.end()
    writejson(R/'compatibility.json',dict(semantic=proof,kernel_calibration=perf))


@torch.inference_mode()
def main():
    from smoke import smoke
    smoke()
    import breadth_trial
    breadth_trial.MultiLengthArchive=Matched
    items=json.loads((R/'breadth_questions.json').read_text())
    model=os.environ['MATCH_MODEL']
    dev=next(x for x in items if x['rank']==4)
    selected=[x for x in items if x['rank']<4]
    assert len(selected)==12 and dev['index'] not in {x['index'] for x in selected}
    st=Study(selected+[dev]);gate(st,dev)
    tags=('pace','pacex','dasc_total','dasc_host')
    sample=selected[0];bank=st.source(sample)
    for p in ([81,513] if model=='27b' else [81]):
        for tag in tags:st.trial(sample,p,tag,'free',bank)
    print('FORMAL_START',model,flush=True)
    sched=selected.copy();random.Random(863992).shuffle(sched)
    out=R/'paired.json'
    rows=json.loads(out.read_text()) if out.exists() else []
    done={(r['j'],r['pause'],r['tag'],r['mode']) for r in rows}
    for item in sched:
        lengths=[81,513] if model=='27b' and item['rank']<2 else [81]
        plan=[(p,tag,mode) for p in lengths for tag in tags for mode in ('free','fixed8')]
        j=item['index']
        random.Random(140+j).shuffle(plan)
        bank=st.source(item)
        for p,tag,mode in plan:
            if (j,p,tag,mode) in done:continue
            r=st.trial(item,p,tag,mode,bank);rows.append(r)
            writejson(out,rows)
        print('DONE_ITEM',j,len(rows),flush=True)
    assert len(rows)==(144 if model=='27b' else 96)
    print('DONE_MATCH',model,len(rows),flush=True)
if __name__=='__main__':main()
