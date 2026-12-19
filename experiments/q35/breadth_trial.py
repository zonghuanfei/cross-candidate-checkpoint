"""Paired time, answer-label and fixed-history evaluations for additional public tasks."""
import argparse
import collections
import hashlib
import json
import random
import time
import uuid
from pathlib import Path

import torch
from transformers import AutoTokenizer
from pc_independent_trial import Archive, Control
from pc_free_answers import AnswerReadout
from wide_engine import B, R, T, SamplingParams, engine, writejson
from wide_other import Other
from pause_shared_io import Side
from shock_tasks import plan, question
from abl2026_timer import stamp

TAGS = ('pace', 'row64', 'pacex')
LENGTHS = (81, 257, 513)
OUT = R / 'breadth_runs.json'
BANKS = R / 'breadth_banks'
UNSCORED = 100000
def digest(tokens):
    return hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest()

def prompts(items):
    tok = AutoTokenizer.from_pretrained('/model',local_files_only=True)
    enc = lambda text: tok.encode(text,add_special_tokens=False)
    _, examples = plan()
    out = {}
    for item in items:
        j=item['index']; pool=examples.copy();random.Random(71314+j).shuffle(pool)
        tail=enc('\nNow solve this question. Explain your reasoning.\n'+question(item)+'\nAnswer:\n')
        demos=enc('Examples:\n'+'\n\n'.join(question(v)+'\nAnswer: '+chr(65+int(v['answer'])) for v in pool))
        assert 0 < 3200-len(tail) <= len(demos)
        tokens=demos[:3200-len(tail)]+tail+enc('Let')
        assert len(tokens)==3201
        out[j]={'prompt_token_ids':tokens}
    return out

class MultiLengthArchive(Archive):
    def __init__(self,ctl):
        super().__init__(ctl)
        self.sides={}
        # Every arm at a given length uses the same pinned host pages. The largest
        # suffix is 513 tokens and each private token occupies 32 KiB per candidate.
        self.large_host=torch.empty(B*(4*2**20+513*10240),dtype=torch.uint8,pin_memory=True)
        self.pace=ctl.pace
    def setup_at(self,aux,obs,layers,length):
        attn=[v for (_,b),v in aux.attn.items() if b==B]
        actual={int(v['length'].min())-3200 for v in attn}|{int(v['length'].max())-3200 for v in attn}
        assert len(attn)==10 and actual=={length},('unexpected KV length',actual,length)
        if length not in self.sides:
            side=Side(aux,obs,layers,B,length,start=3200)
            assert side.raw.numel()<=self.large_host.numel()
            side.host=self.large_host[:side.raw.numel()].view_as(side.raw)
            self.sides[length]=side
        self.side=self.sides[length];self.pace.prepare_tail(length%8)

class Study:
    def __init__(self,items):
        self.aux=Other();self.ctrl=Control()
        model,self.obs,_=engine()
        self.model=model;self.e=model.llm_engine
        self.arc=MultiLengthArchive(self.ctrl);self.prompts=prompts(items)
        self.read=AnswerReadout()
        self.read.items.update({(v['suite'],v['id']):v for v in items})
        self.timer0=time.perf_counter()
        self.rows=json.loads(OUT.read_text()) if OUT.exists() else []
        self.done={(r['j'],r['pause'],r['mode'],r['tag']) for r in self.rows}
    def start(self,j,tag,length,paths,seed_offset=0):
        assert not self.e.has_unfinished_requests()
        prompt=self.prompts[j];seed=716159+j*128+seed_offset
        self.ctrl.set('native');T['active']=False;self.obs.reset();self.ctrl.pace.reset();self.e.reset_prefix_cache()
        self.model.generate([prompt],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
        T.update(active=True,seed=seed,bank=paths,cursor=[0]*B,top=[[] for _ in range(B)],score_after=UNSCORED)
        ids=[]
        for i in range(B):
            rid=uuid.uuid4().hex;ids.append(rid)
            self.e.add_request(rid,prompt,SamplingParams(max_tokens=length,temperature=.85,top_p=.95,seed=seed+i,ignore_eos=True))
        self.ctrl.set(tag,1)
        return ids
    def step(self,tag,n):
        self.ctrl.set(tag,n)
        out=self.e.step()
        assert len(out)==B and len(out[0].outputs[0].token_ids)==n,(n,len(out))
        return out
    def end(self):
        T['active']=False;self.ctrl.set('native')
        assert not self.e.has_unfinished_requests()
    def source(self,item):
        j=item['index'];path=BANKS/f'{j}.json';psha=digest(self.prompts[j]['prompt_token_ids'])
        if path.exists():
            data=json.loads(path.read_text());assert data['prompt_sha']==psha
            return data
        length=max(item['lengths'])+8;ids=self.start(j,'pace',length,None)
        for n in range(1,length+1):out=self.step('pace',n)
        words={v.request_id:list(v.outputs[0].token_ids) for v in out}
        paths=[words[k] for k in ids];assert min(map(len,paths))==length and len(set(map(tuple,paths)))>=2
        self.end();reference={}
        if item['rank']<4:
            windows={p+i for p in item['lengths'] for i in range(1,9)}
            ids=self.start(j,'native',length,paths)
            for n in range(1,length+1):
                T['score_after']=0 if n in windows else UNSCORED
                self.step('native',n)
            assert all(len(t)==len(windows) for t in T['top'])
            for i,p in enumerate(sorted(item['lengths'])):reference[str(p)]=[t[i*8:i*8+8] for t in T['top']]
            self.end()
        data=dict(prompt_sha=psha,paths=paths,reference=reference)
        writejson(path,data)
        return data
    def trial(self,item,p,tag,mode,bank):
        j=item['index'];fixed=mode=='fixed8'
        end=p+8 if fixed else p+32+len(self.read.delim)+1
        ids=self.start(j,tag,end,bank['paths'])
        if not fixed:self.read.start(item,p+32)
        for n in range(1,p+1):out=self.step(tag,n)
        actual={v.request_id:list(v.outputs[0].token_ids) for v in out}
        assert all(actual[rid]==bank['paths'][i][:p] for i,rid in enumerate(ids))
        self.ctrl.pace.check_tick(p);ls=self.obs.current(B)
        self.arc.setup_at(self.aux,self.obs,ls,p)
        # Exclude validation and deliberate clearing of device state from the two measured phases.
        verify=getattr(self,'audit',False)
        if verify:
            original=self.ctrl.pace.big[1:].clone()
            self.arc.side.move(False);original_side=self.arc.side.raw.clone()
        a=stamp();size=self.arc.save(tag,ls);b=stamp()
        self.arc.packed.wipe(ls,self.arc.side,B,0);self.arc.side.move(True)
        if fixed:T['score_after']=p
        else:T['bank']=None
        c=stamp();self.arc.restore(tag,ls,B,0,0)
        if verify:
            torch.cuda.synchronize()
            self.arc.side.move(False)
            assert torch.equal(original_side,self.arc.side.raw),'private KV or convolution failed round trip'
            old=self.ctrl.pace.layout.views(original.reshape(-1,self.ctrl.pace.layout.nbytes))
            cur=self.ctrl.pace.layout.views(self.ctrl.pace.big[1:].reshape(-1,self.ctrl.pace.layout.nbytes))
            for field in ('GCUR','NPTR','KB','UB','KBS','UBS','GB','S','SC'):
                if field in ('S','SC') and tag!='pace':continue
                a0=old[field];a1=cur[field]
                if field in ('KB','UB','KBS','UBS','GB'):a0=a0[:,:,:p%8];a1=a1[:,:,:p%8]
                assert torch.equal(a0,a1),(tag,field)
            print('AUDIT_OK',tag,p,'side, pending fields, and lossless baseline core',flush=True)
        self.step(tag,p+1);d=stamp()
        for n in range(p+2,end+1):self.step(tag,n)
        data=dict(j=j,suite=item['suite'],id=item['id'],rank=item['rank'],pause=p,tag=tag,mode=mode,
                  archive_bytes=size,root_bytes=sum(s['root'].numel()*s['root'].element_size() for s in ls) if tag=='pacex' else 0,pending=p%8,prefix_sha=digest([actual[rid] for rid in ids]))
        if fixed:
            pred=T['top'];truth=bank['reference'][str(p)]
            assert all(len(v)==8 for v in pred)
            data.update(reference=truth,pred=pred)
        else:
            answer=self.read.finish(B)
            data.update(answer=answer,save_ms=(b-a)*1000,restore_ms=(d-c)*1000,pause_ms=((b-a)+(d-c))*1000)
        self.end()
        return data
    def run(self,items):
        BANKS.mkdir(exist_ok=True)
        # Warm all three codecs at each length before formal timing; warmup answers are discarded.
        first=items[0];cache=self.source(first)
        for p in LENGTHS:
            for tag in TAGS:self.trial(first,p,tag,'free',cache)
        print('WARM_OK all lengths and arms',flush=True)
        # Distinct deterministic item order mixes datasets and long/short workloads.
        ordered=list(items);random.Random(863992).shuffle(ordered)
        for item in ordered:
            j=item['index']
            tasks=[(p,m,t) for p in item['lengths'] for m in (['free','fixed8'] if item['rank']<4 else ['free']) for t in TAGS]
            if all((j,p,m,t) in self.done for p,m,t in tasks):continue
            bank=self.source(item);random.Random(29017+j).shuffle(tasks)
            for p,m,t in tasks:
                key=(j,p,m,t)
                if key in self.done:continue
                self.rows.append(self.trial(item,p,t,m,bank));writejson(OUT,self.rows);self.done.add(key)
            print('item',j,item['suite'],item['rank'],'complete',len(self.rows),'elapsed_s',round(time.perf_counter()-self.timer0),flush=True)
        assert len(self.rows)==432,(len(self.rows),'expected 324 free +108 fixed')
        print('BREADTH_DONE',flush=True)

@torch.inference_mode()
def main():
    assert B==32
    items=json.loads((R/'breadth_questions.json').read_text());assert len(items)==60
    Study(items).run(items)

if __name__=='__main__':main()
