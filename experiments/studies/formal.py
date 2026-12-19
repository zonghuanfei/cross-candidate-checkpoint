from study_rd import *
from score import choose
import statistics
from pace_dasc import HeadArchive

@torch.inference_mode()
def main():
    pilot=json.loads((R/'pilot_results.json').read_text());decision=choose(pilot);writejson(R/'promotion.json',decision)
    print('LOCKED',decision['selected'],decision['baselines'],flush=True)
    tags=['pacex',*decision['selected'],*decision['baselines']]
    items=[i for i in json.loads((R/'breadth_questions.json').read_text()) if i['rank']<4]
    assert len(items)==12
    st=newstudy(items);st.arc.init(json.loads((R/'learned.json').read_text()))
    if decision['selected']:
        ref=decision['selected'][0];v=st.arc.blobs[ref]
        gram=st.ctrl.pace;gram.prepare_tail(1)
        budget=v['zs'][-1]+v['root']+gram.tail_width*32*48
        H=torch.tensor(json.loads((R/'dasc_masks.json').read_text())['horizons'],dtype=torch.float64)
        dasc=HeadArchive(st.arc,budget,H)
        s0=st.arc.save;r0=st.arc.restore
        st.arc.save=lambda tag,ls:dasc.save(st.arc.side) if tag=='dnew' else s0(tag,ls)
        st.arc.restore=lambda tag,ls,keep,slot,row:dasc.restore(st.arc.side) if tag=='dnew' else r0(tag,ls,keep,slot,row)
        old=st.ctrl.set;st.ctrl.set=lambda tag,n=2:old('pace' if tag=='dnew' else tag,n)
        tags+=['dnew'];writejson(R/'dasc_budget.json',dict(matched_to=ref,**dasc.info))
        # Tune on one development case without using final labels, as in the original DASC comparison.
        dev=next(i for i in json.loads((R/'breadth_questions.json').read_text()) if i['rank']==4)
        from breadth_trial import prompts
        st.prompts.update(prompts([dev]));source=st.source(dev)
        st.start(dev['index'],'pace',82,source['paths'])
        for n in range(1,82):st.step('pace',n)
        gram.check_tick(81);ls=st.obs.current(32);st.arc.setup_at(st.aux,st.obs,ls,81);snap=gram.big.clone();tm={}
        opts=[(1024,8),(2048,8),(4096,8),(2048,32)]
        for rep in range(4):
            random.Random(721+rep).shuffle(opts)
            for cfg in opts:
                dasc.tile,dasc.chunk=cfg;gram.big.copy_(snap);stamp()
                a=stamp();dasc.save(st.arc.side);stamp();dasc.restore(st.arc.side);b=stamp()
                if rep:tm.setdefault(str(cfg),[]).append((b-a)*1000)
        cfg=min(opts,key=lambda k:statistics.median(tm[str(k)]));dasc.tile,dasc.chunk=cfg
        gram.big.copy_(snap);st.step('pace',82);st.end();del snap
        writejson(R/'dasc_timing.json',dict(chosen=cfg,samples=tm))
    from audit_packets import audit
    dev=next(i for i in json.loads((R/'breadth_questions.json').read_text()) if i['rank']==4)
    audit(st,dev,tags)
    it=items[0];bank=st.source(it)
    for p in (81,513):
        for t in tags:trial(st,it,p,t,'free',bank)
    rows=[];out=R/'formal_results.json'
    if out.exists():rows=json.loads(out.read_text())
    done={(r['j'],r['pause'],r['tag'],r['mode']) for r in rows}
    seq=items.copy();random.Random(863992).shuffle(seq)
    for it in seq:
        j=it['index'];bank=st.source(it)
        tasks=[(p,t,m) for p in ((81,513) if it['rank']<2 else (81,)) for t in tags for m in ('free','fixed8')]
        random.Random(10893+j).shuffle(tasks)
        for p,t,m in tasks:
            if (j,p,t,m) not in done:
                rows.append(trial(st,it,p,t,m,bank));writejson(out,rows)
        print('FORMAL_ITEM',j,len(rows),flush=True)
    assert len(rows)==36*len(tags);print('FORMAL_DONE',len(rows),flush=True)
if __name__=='__main__':main()
