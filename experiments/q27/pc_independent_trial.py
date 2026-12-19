"""Paired live-width scaling with actual candidate generation and pinned-host checkpoints."""
import argparse,os,json,uuid,random
from pathlib import Path
import torch
from wide_engine import engine,B,T,R,SamplingParams,writejson,gdn
from wide_other import Other
from wide_pace import FastPace
from wide_pace_cross import PaceCross
from pc_independent import Independent
import wide_tiles
from wide_storage import Byte
from wide_dasc import WideDasc
from speed_direct import Direct
from pause_shared_io import Side
from pause_equal_bench import Path as Transport
from pause_host_memory import calibrate
from abl2026_timer import stamp
from vllm.compilation.cuda_graph import CUDAGraphWrapper,get_forward_context,is_forward_context_available

class Control:
    def __init__(self):
        self.byte=Byte(B);self.pace=FastPace(B);self.mode='native';self.kernel='native'
        tables={};op=gdn.fused_recurrent_gated_delta_rule_packed_decode
        def layer(**kw):
            if self.kernel in ('byte','byte0'):return self.byte.run(self.kernel=='byte0',op,**kw)
            if self.kernel in ('pace','pace0'):return self.pace.run(self.kernel=='pace0',op,**kw)
            return op(**kw)
        gdn.fused_recurrent_gated_delta_rule_packed_decode=layer
        original=CUDAGraphWrapper.__call__
        def dispatch(obj,*args,**kwargs):
            if not is_forward_context_available():return original(obj,*args,**kwargs)
            ctx=get_forward_context();d=ctx.batch_descriptor;m=ctx.cudagraph_runtime_mode
            count=getattr(d,'num_tokens',None)
            if getattr(m,'name','')!='FULL' or m!=obj.runtime_mode or count not in (1,B):return original(obj,*args,**kwargs)
            native=obj.concrete_cudagraph_entries;modes=['native','pace']+(['byte','byte0','pace0'] if count==B else [])
            modes_tables={k:native if k=='native' else tables.setdefault((id(obj),k),{}) for k in modes}
            pick=self.mode if self.mode in modes else 'native'
            def invoke(k):
                obj.concrete_cudagraph_entries=modes_tables[k];self.kernel=k
                return original(obj,*args,**kwargs)
            try:
                if any(d not in v for v in modes_tables.values()):
                    values={k:invoke(k) for k in modes};return values[pick]
                return invoke(pick)
            finally:obj.concrete_cudagraph_entries=native;self.kernel=self.mode
        CUDAGraphWrapper.__call__=dispatch
    def set(self,tag,n=2):
        tag='pace' if tag in ('pacex','row64','rowres') else 'byte' if tag in ('dasc','tiles') else tag
        self.mode=self.kernel=tag+('0' if tag!='native' and n==1 else '')

class Archive:
    def __init__(self,ctl):
        self.cross=Transport('cross',None,B);self.packed=Transport('pace',ctl.pace,B)
        self.cross.big=Direct(self.cross.big,ctl.byte,'cross')
        sidepages=torch.empty(B*6*2**20,dtype=torch.uint8,pin_memory=True)
        host,sidepages,info,self.registration=calibrate(self.packed.host.reshape(-1),sidepages)
        self.packed.host=host.view_as(self.packed.host);self.cross.host=host[:self.cross.host.numel()].view_as(self.cross.host)
        self.dasc=WideDasc(B,ctl.byte,host);self.sidepages=sidepages;self.side=None
        self.tiles=wide_tiles.transport(self.cross,B,ctl.byte,self.dasc.raw,host) if B>32 else None
        self.ctl=ctl;self.pc=PaceCross(self);self.independent=Independent(self);writejson(R/f'pcsimple{B}_placement.json',info)
    def setup(self,aux,obs,ls):
        items=[v for (_,b),v in aux.attn.items() if b==B]
        counts={int(v['length'].min())-3200 for v in items}|{int(v['length'].max())-3200 for v in items}
        assert len(counts)==1 and len(items)==16,counts
        length=counts.pop();assert length==81,(B,length)
        if self.side is None:
            self.side=Side(aux,obs,ls,B,length,start=3200)
            self.side.host=self.sidepages[:self.side.raw.numel()].view_as(self.side.raw)
        self.ctl.pace.prepare_tail(1)
    def save(self,tag,ls):
        if tag in ('row64','rowres'):return self.independent.save(tag,ls,self.side)
        if tag=="pacex":return self.pc.save(ls,self.side)
        if tag=='dasc':return self.dasc.save(ls,self.side,self.cross)
        tr=self.packed if tag=='pace' else self.tiles if tag=='tiles' else self.cross
        tr.save(ls if tag=='pace' else self.ctl.byte.layers(ls),self.side,'pipe' if tag=='pace' else 'chunk',tr.events())
        return tr.pack_size()+self.side.host.numel()
    def restore(self,tag,ls,keep,slot,row):
        if tag in ('row64','rowres'):return self.independent.restore(tag,keep,slot,row,self.side)
        if tag=="pacex":return self.pc.restore(ls,self.side,keep,slot,row)
        if tag=='dasc':return self.dasc.restore(keep,slot,row,self.side,self.cross)
        tr=self.packed if tag=='pace' else self.tiles if tag=='tiles' else self.cross
        if tag=='tiles' and keep==1:return wide_tiles.restore_one(tr,ls,self.side,row,slot)
        tr.restore(ls if keep==1 or tag=='pace' else self.ctl.byte.layers(ls),self.side,slot,row,keep,'pipe' if tag=='pace' else 'chunk',tr.events())

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--docs',default='1,5,9,13,17,25');ap.add_argument('--reps',type=int,default=3)
    a=ap.parse_args();docs=list(map(int,a.docs.split(',')))
    aux=Other();ctl=Control();model,obs,ps=engine();e=model.llm_engine;arc=Archive(ctl)
    base=R/f'pcsimple{B}_runs.json';rows=json.loads(base.read_text()) if base.exists() else []
    qp=R/f'pcsimple{B}_quality.json';quality=json.loads(qp.read_text()) if qp.exists() else []
    bp=R/'width_shared_bank.json';bank=json.loads(bp.read_text()) if bp.exists() else {}
    tags=['pace','pacex','row64','rowres']
    for j in docs:
        q=ps[j]
        if str(j) not in bank:
            assert B==32
            bank[str(j)]=dict(history=q['sha'],paths=[])
            for block in range(4):
                e.reset_prefix_cache();ctl.set('native');obs.reset();T['active']=False
                prompt={'prompt_token_ids':q['tokens']}
                model.generate([prompt],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
                pp=[SamplingParams(max_tokens=89,temperature=.85,top_p=.95,seed=772091+j*256+block*32+i,ignore_eos=True) for i in range(32)]
                out=model.generate([prompt]*32,pp,use_tqdm=False)
                bank[str(j)]['paths'].extend([list(z.outputs[0].token_ids) for z in out])
            assert len(set(map(tuple,bank[str(j)]['paths'])))>100
            writejson(bp,bank)
        entry=bank[str(j)];assert entry['history']==q['sha'] and len(entry['paths'])==128
        paths=entry['paths'][:B]
        def trial(tag,keep,kind):
            warm=kind=='warm';score=kind=='quality';end=89 if score else 82
            seed=825123+j*256
            ctl.set('native');T['active']=False;e.reset_prefix_cache();obs.reset();ctl.pace.reset()
            begin=stamp();prompt={'prompt_token_ids':q['tokens']}
            model.generate([prompt],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
            shared=stamp()
            T.update(active=True,seed=seed,bank=paths,cursor=[0]*B,top=[[] for i in range(B)],score_after=81 if score else 999)
            ids=[]
            for i in range(B):
                rid=uuid.uuid4().hex;ids.append(rid)
                e.add_request(rid,prompt,SamplingParams(max_tokens=end,temperature=.85,top_p=.95,seed=seed+i,ignore_eos=True))
            for n in range(1,82):
                ctl.set(tag,n);out=e.step()
                assert len(out)==B and all(len(z.outputs[0].token_ids)==n for z in out),('requested width was not scheduled',B,n,len(out))
                if warm and tag in ('pace','pacex','row64','rowres') and n in (1,8,81):ctl.pace.check_tick(n)
            paused=stamp();ls=[v for (ptr,b),v in obs.layers.items() if b==B]
            assert len(ls)==48
            chosen=(j+7)%B;row=next(r for r,o in T['row_owner'].items() if o==chosen);slot=int(ls[0]['mapping'][row]);size=0
            if warm:
                assert all(int(v['bad'])==0 and int(v['time'])==80 and len(v['saved'].unique())==B for v in ls)
                if tag not in ('pace','pacex','row64','rowres'):assert all(torch.equal(v['saved'],ctl.byte.owners[i]) for i,v in enumerate(ls))
                arc.setup(aux,obs,ls)
            if warm and tag in ('row64','rowres'):expected=arc.independent.reference(tag,ls,keep,slot)
            if tag!='native':size=arc.save(tag,ls)
            saved=stamp()
            if keep==1:e.abort_request([rid for i,rid in enumerate(ids) if i!=chosen])
            if warm:
                if tag in ('pace','pacex','row64','rowres'):arc.packed.wipe(ls,arc.side,keep,slot)
                else:
                    ctl.byte.q.zero_();ctl.byte.scale.zero_()
                    if keep==1:arc.cross.wipe(ls,arc.side,keep,slot)
                arc.side.raw.zero_();arc.side.move(True)
            resume=stamp()
            if tag!='native':arc.restore(tag,ls,keep,slot,row)
            if warm and tag in ('row64','rowres'):
                torch.cuda.synchronize();arc.independent.verify(expected,keep)
            ctl.set(tag);out=e.step();finished=stamp();assert len(out)==keep
            for step in range(83,end+1):
                out=e.step();assert len(out)==keep
            assert not e.has_unfinished_requests();T['active']=False;ctl.set('native')
            if score:return dict(j=j,tag=tag,keep=keep,pred=T['top'],sha=q['sha'])
            return dict(j=j,b=B,tag=tag,keep=keep,bytes=size,gen_ms=(paused-shared)*1000,save_ms=(saved-paused)*1000,restore_ms=(finished-resume)*1000,pause_ms=(saved-paused+finished-resume)*1000,e2e_ms=(finished-begin)*1000)
        if j==docs[0]:
            for t in tags:
                for k in [1,B]:trial(t,k,'warm')
                print('wide verified',B,t,flush=True)
        for tag in ['native']+tags:
            if not any(z['j']==j and z['tag']==tag for z in quality):
                quality.append(trial(tag,B,'quality'));writejson(qp,quality)
        for rep in range(a.reps):
            opts=[(t,k) for t in tags for k in (1,B)]
            random.Random(329919+j*107+rep).shuffle(opts)
            for t,k in opts:
                if any((z['j'],z['tag'],z['keep'],z['rep'])==(j,t,k,rep) for z in rows):continue
                z=trial(t,k,'time');z['rep']=rep;rows.append(z);writejson(base,rows)
                print('wide',B,j,t,k,round(z['e2e_ms']),round(z['pause_ms'],2),flush=True)
    replay_file=R/f'pcsimple{B}_replay.json'
    records=json.loads(replay_file.read_text()) if replay_file.exists() else []
    ctl.set('native');T['active']=False
    for j in docs:
        q=ps[j];chosen=(j+7)%B;prompt=q['tokens']
        for rep in range(a.reps):
            levels=[1,B];random.Random(65993+j*100+rep).shuffle(levels)
            for keep in levels:
                if any((z['j'],z['rep'],z['keep'])==(j,rep,keep) for z in records):continue
                e.reset_prefix_cache()
                model.generate([{'prompt_token_ids':prompt}],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
                shared=stamp()
                paths=bank[str(j)]['paths']
                ids=[chosen] if keep==1 else list(range(B))
                requests=[{'prompt_token_ids':prompt+paths[i][:81]} for i in ids]
                out=model.generate(requests,SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
                end=stamp()
                cached=[int(v.num_cached_tokens) for v in out]
                assert len(out)==keep and all(v==3200 for v in cached),(j,keep,cached)
                records.append(dict(j=j,rep=rep,keep=keep,ms=(end-shared)*1000,cached=cached,first=[int(v.outputs[0].token_ids[0]) for v in out]))
                writejson(replay_file,records)
    print('WIDTH_DONE',B,flush=True)
if __name__=='__main__':main()
