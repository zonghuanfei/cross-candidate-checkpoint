"""Same card, same question IDs, a second compatible Qwen checkpoint."""
import json
import random
import time
import torch
from breadth_trial import Study, B, R, OUT, BANKS, writejson

@torch.inference_mode()
def main():
    assert B==32
    items=json.loads((R/'breadth_questions.json').read_text())
    items=[dict(v,lengths=[81,513]) for v in items if v['rank']<4]
    assert len(items)==12
    study=Study(items);BANKS.mkdir(exist_ok=True)
    sample=items[0];bank=study.source(sample)
    study.audit=True
    for p in (81,513):
        for t in ('pace','pacex'):study.trial(sample,p,t,'free',bank)
    study.audit=False
    print('WARM_OK 35B MoE checkpoint',flush=True)
    random.Random(863992).shuffle(items)
    for v in items:
        j=v['index']
        tasks=[(p,m,t) for p in (81,513) for m in ('free','fixed8') for t in ('pace','pacex')]
        if all((j,*task) in study.done for task in tasks):continue
        bank=study.source(v);random.Random(29017+j).shuffle(tasks)
        for p,m,t in tasks:
            if (j,p,m,t) in study.done:continue
            study.rows.append(study.trial(v,p,t,m,bank));writejson(OUT,study.rows)
            study.done.add((j,p,m,t))
        print('item',j,v['suite'],'complete',len(study.rows),'elapsed_s',round(time.perf_counter()-study.timer0),flush=True)
    assert len(study.rows)==96
    print('SECOND_DONE',flush=True)
if __name__=='__main__':main()
