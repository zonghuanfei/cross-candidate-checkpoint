"""Small conditional check of an entirely live group at token 513."""
import json
import random
import time
from pathlib import Path
import torch
from breadth_trial import Study,R,T,OUT,B,writejson,UNSCORED,digest

@torch.inference_mode()
def main():
    assert B==32
    items=[dict(v,lengths=[513]) for v in json.loads((R/'breadth_questions.json').read_text()) if v['rank']<2]
    assert len(items)==6
    study=Study(items);end_ids=set(json.loads((R.parent/'breadth_models.json').read_text())['qwen']['generation_config.json_end_markers']['eos_token_id'])
    status=R/'live_sampling.json';stats=json.loads(status.read_text()) if status.exists() else {}
    warmed=False
    for item in items:
        j=item['index'];path=R/f'livebank_{j}.json'
        if str(j) in stats and stats[str(j)]['eligible']<32:continue
        if path.exists():bank=json.loads(path.read_text())
        else:
            base=json.loads((R.parent/'breadth_banks'/f'{j}.json').read_text())
            assert base['prompt_sha']==digest(study.prompts[j]['prompt_token_ids'])
            survive=[];drawn=0
            for wave in range(5):
                if wave==0:words=base['paths']
                else:
                    ids=study.start(j,'pace',521,None,seed_offset=wave*1000000)
                    for n in range(1,522):out=study.step('pace',n)
                    vals={v.request_id:list(v.outputs[0].token_ids) for v in out}
                    words=[vals[k] for k in ids];study.end()
                assert all(len(x)==521 for x in words)
                drawn+=len(words);survive.extend(x for x in words if not end_ids.intersection(x[:513]))
                if len(survive)>=32:break
            stats[str(j)]=dict(suite=item['suite'],id=item['id'],drawn=drawn,eligible=len(survive),kept=min(32,len(survive)))
            writejson(status,stats)
            if len(survive)<32:
                print('insufficient live candidates',j,len(survive),'of',drawn,flush=True);continue
            words=survive[:32]
            study.start(j,'native',521,words)
            for n in range(1,522):
                T['score_after']=0 if n>513 else UNSCORED
                study.step('native',n)
            assert all(len(z)==8 for z in T['top'])
            ref=[list(z) for z in T['top']];study.end()
            bank={'paths':words,'reference':{'513':ref},'prompt_sha':base['prompt_sha']}
            writejson(path,bank)
        if not warmed:
            for tag in ('pace','pacex'):study.trial(item,513,tag,'free',bank)
            warmed=True
        tasks=[(tag,mode) for tag in ('pace','pacex') for mode in ('free','fixed8')]
        random.Random(7541+j).shuffle(tasks)
        for tag,mode in tasks:
            if (j,513,mode,tag) in study.done:continue
            r=study.trial(item,513,tag,mode,bank)
            study.rows.append(r);writejson(OUT,study.rows);study.done.add((j,513,mode,tag))
        print('live item',j,item['suite'],len(study.rows),'elapsed_s',round(time.perf_counter()-study.timer0),flush=True)
    assert len(stats)==6 and len(study.rows)==4*sum(x['eligible']>=32 for x in stats.values())
    if not OUT.exists():writejson(OUT,[])
    print('LIVE_DONE',flush=True)
if __name__=='__main__':main()
