"""Both codecs get the same side buffers, copy streams, split DMA and timing boundaries."""
import argparse,statistics,os
import abl2026_base as base
from abl2026_base import *
from pause_group_active import GroupActive
from pace_checkpoint_cuda import make,restore_one
from other_state import Other
from live_trip import Extra
from abl2026_timer import stamp
from pause_shared_io import Side
from pause_pace_transport import Transport

def cli():
    ap=argparse.ArgumentParser()
    ap.add_argument('codec',choices=['cross','pace'])
    ap.add_argument('--b',type=int,default=32)
    ap.add_argument('--n',type=int,default=81)
    ap.add_argument('--docs',default='0,4,8,12,16,20,24,28')
    ap.add_argument('--reps',type=int,default=3)
    ap.add_argument('--tag',default='main')
    ap.add_argument('--policies',default='serial,pipe,chunk')
    return ap.parse_args()

class Path:
    def __init__(self,codec,active,b):
        self.name=codec;self.active=active;self.b=b;self.small=None
        self.owners=torch.arange(b,dtype=torch.int32,device='cuda')
        if codec=='cross':
            self.big=make('cross',b);self.small=make('cross',1)
            self.host=torch.empty_like(self.big.raw,device='cpu',pin_memory=True)
        else:self.host=torch.empty((b,30,active.compact),device='cpu',dtype=torch.uint8,pin_memory=True)
        self.stager=Transport(active) if active else None;self.arena=None
        self.copy=torch.cuda.Stream();self.side_stream=torch.cuda.Stream()
    def events(self):
        return {k:[torch.cuda.Event(enable_timing=True) for _ in range(2)] for k in ['enc','side_save','core_out','side_out','core_in','dec','side_in','side_restore']}
    def save(self,layers,side,policy,m):
        comp=torch.cuda.current_stream()
        dma=comp if policy=='serial' else self.copy
        aux=comp if policy=='serial' else self.side_stream
        def sidepart():
            m['side_save'][0].record();side.move(False);m['side_save'][1].record()
            m['side_out'][0].record();side.host.copy_(side.raw,non_blocking=True);m['side_out'][1].record()
        if policy!='serial':
            with torch.cuda.stream(aux):sidepart()
        if self.name=='pace':
            with torch.cuda.stream(dma):
                m['core_out'][0].record()
                if policy in ('stage','blob'):self.stager.transfer(self.b,0,True,policy=='blob',self.arena)
                else:self.active.transfer(self.host,self.b,0,True)
                m['core_out'][1].record()
        else:
            width=8 if policy in ('chunk','pad','fused') else 30
            m['enc'][0].record()
            for start in range(0,30,width):
                end=min(30,start+width)
                for i in range(start,end):
                    s=layers[i];self.big.encode(i,s['state'],s['saved'],s['root'])
                if end==30:m['enc'][1].record()
                dma.wait_stream(comp)
                with torch.cuda.stream(dma):
                    if start==0:m['core_out'][0].record()
                    self.host[start:end].copy_(self.big.raw[start:end],non_blocking=True)
                    if end==30:m['core_out'][1].record()
        if policy=='pad':
            with torch.cuda.stream(dma):
                self.pad_host[:self.pad_out].copy_(self.pad_device[:self.pad_out],non_blocking=True)
        if policy=='serial':sidepart()
    def restore(self,layers,side,slot,row,keep,policy,m):
        main=torch.cuda.current_stream()
        cp=main if policy=='serial' else self.copy
        aux=main if policy=='serial' else self.side_stream
        def aside():
            h=side.host[slot:slot+1] if keep==1 else side.host
            m['side_in'][0].record();side.raw[:keep].copy_(h,non_blocking=True);m['side_in'][1].record()
            m['side_restore'][0].record();side.move(True,row=row,single=keep==1);m['side_restore'][1].record()
        if policy!='serial':
            with torch.cuda.stream(aux):aside()
        if self.name=='pace':
            with torch.cuda.stream(cp):
                m['core_in'][0].record()
                if policy in ('stage','blob'):self.stager.transfer(keep,slot,False,policy=='blob',self.arena)
                else:self.active.transfer(self.host,keep,slot,False)
                m['core_in'][1].record()
            main.wait_stream(cp)
        else:
            width=8 if policy in ('chunk','pad') and keep>1 else 30
            dst=self.small if keep==1 else self.big
            for k in range(0,30,width):
                with torch.cuda.stream(cp):
                    if k==0:m['core_in'][0].record()
                    if keep==1:restore_one(self.big,self.small,self.host,slot)
                    else:dst.raw[k:k+width].copy_(self.host[k:k+width],non_blocking=True)
                    if k+width>=30:m['core_in'][1].record()
                main.wait_stream(cp)
                if k==0:m['dec'][0].record()
                for i in ([] if policy=='fused' else range(k,min(30,k+width))):
                    s=layers[i];ix=s['saved'][slot:slot+1] if keep==1 else s['saved']
                    dst.restore(i,s['state'],self.owners[:keep],ix,s['root'])
                if k+width>=30:m['dec'][1].record()
        if policy=='pad':
            diff=self.pad_out if keep==self.b else self.pad_one
            with torch.cuda.stream(cp):self.pad_device[:diff].copy_(self.pad_host[:diff],non_blocking=True)
            main.wait_stream(cp)
        if policy=='serial':aside()
        else:main.wait_stream(aux)
    def pack_size(self):
        return self.host.numel()+(self.active.tail_width*self.b*30 if self.name=='pace' else 0)
    def wipe(self,layers,side,keep,slot):
        if self.name=='pace':(self.active.small[1:] if keep==1 else self.active.big[1:]).zero_()
        else:
            for l in layers:
                ix=l['saved'][slot:slot+1] if keep==1 else l['saved']
                l['state'].index_fill_(0,ix.long(),0)
        side.raw.zero_()
    def profile(self,m):
        fields=m.keys() if self.name=='cross' else [k for k in m if k not in ('enc','dec')]
        return {k:m[k][0].elapsed_time(m[k][1]) for k in fields}

@torch.inference_mode()
def main(a=None,shared=None):
    a=a or cli();b=a.b;pause=a.n;assert b in (16,32) and pause+1<=89
    if shared is None:
        aux=Other();active=None
        if a.codec=='pace':
            active=GroupActive(b);orig=gdn.fused_recurrent_gated_delta_rule_packed_decode
            gdn.fused_recurrent_gated_delta_rule_packed_decode=lambda **kw:active(orig,**kw)
        model,obs,prompts=engine()
        codec=Path(a.codec,active,b)
    else:
        aux,model,obs,prompts,paths=shared
        codec=paths[a.codec];active=codec.active
    base.B=b;base.PAUSE=pause;base.END=pause+1;e=model.llm_engine
    out=R/f'pause_equal_{a.tag}_{a.codec}_{b}_{pause}.json'
    rows=json.loads(out.read_text()) if out.exists() else []
    native=json.loads((R/'abl2026_native.json').read_text())
    side=None
    for j in map(int,a.docs.split(',')):
        q=prompts[j];words=[v[:pause+1] for v in native[j]['bank'][:b]]
        if active:active.reset()
        def capture(layers):
            can,rr=order(layers,b)
            ex=Extra(aux,obs,b,3136);ex.move(False)
            if active:
                if hasattr(active,'check_tick'):active.check_tick(pause)
                active.boundary();data=active.big[1:].clone();roots=None
            else:data=[s['state'].index_select(0,s['saved'].long()) for s in layers];roots=[s['root'].clone() for s in layers]
            return data,roots,ex.raw.clone(),can,rr
        T['score_after']=pause
        if shared is not None:
            import time
            fn=e.step;regular=[]
            def traced_step(*args,**kwargs):
                if not T.get('active') or T.get('bank') is None:return fn(*args,**kwargs)
                pos=min(T['cursor']);t0=time.perf_counter();out=fn(*args,**kwargs)
                if 8<=pos<pause-2:regular.append(1000*(time.perf_counter()-t0))
                return out
            e.step=traced_step
            try:_,natural,ss=run(model,obs,j,q,capture,words)
            finally:e.step=fn
            path=R/f'pause_steady_{a.tag}_{a.codec}_{b}_{pause}.json';stats=json.loads(path.read_text()) if path.exists() else {}
            assert len(regular)>50
            stats[str(j)]=regular;writejson(path,stats)
        else:_,natural,ss=run(model,obs,j,q,capture,words)
        truth,roots,private,can0,rr0=ss
        validated=False; gold={}
        for rep in range(a.reps+1):
            opts=[(p,k) for p in a.policies.split(',') for k in (1,b)]
            random.Random(553911+j*97+rep).shuffle(opts)
            for policy,keep in opts:
                if rep and any(x['j']==j and x['rep']==rep and x['policy']==policy and x['keep']==keep for x in rows):continue
                startpos=pause-2;seed=324227+j*64;ids=[];obs.reset()
                if active:active.reset()
                T.update(active=True,seed=seed,bank=[v[startpos:] for v in words],cursor=[0]*b,top=[[] for _ in range(b)],score_after=999)
                for i in range(b):
                    uid=uuid.uuid4().hex;ids.append(uid)
                    e.add_request(uid,{'prompt_token_ids':q['tokens']+words[i][:startpos]},SamplingParams(max_tokens=3,ignore_eos=True,temperature=.85,top_p=.95,seed=seed+i))
                seen={}
                while len(seen)<b:
                    for z in e.step():
                        if z.outputs:seen[z.request_id]=len(z.outputs[0].token_ids)
                assert set(seen.values())=={1}
                oo=e.step();assert len(oo)==b and all(list(z.outputs[0].token_ids)==words[ids.index(z.request_id)][startpos:pause] for z in oo)
                ls=obs.current(b);can,rr=order(ls,b);sel=(7+j)%b;slot=can.index(sel);row=rr.index(sel)
                ic=torch.tensor([can0.index(o) for o in can],device='cuda');ir=torch.tensor([rr0.index(o) for o in rr],device='cuda')
                if active:torch.index_select(truth,0,ic,out=active.big[1:])
                else:
                    for k,s in enumerate(ls):
                        s['state'].index_copy_(0,s['saved'].long(),truth[k].index_select(0,ic));s['root'].copy_(roots[k])
                ex=Extra(aux,obs,b,3136)
                for kind,z,n,_,_ in ex.entries:
                    torch.index_select(private[z:z+n].view(b,-1),0,ic if kind=='conv' else ir,out=ex.raw[z:z+n].view(b,-1))
                ex.move(True)
                if side is None:
                    side=Side(aux,obs,ls,b,ex.count)
                    if hasattr(codec,'side_arena'):side.host=codec.side_arena[:side.raw.numel()].view_as(side.raw)
                if not validated:
                    side.validate(ex);validated=True
                    if codec.stager and any(p in a.policies.split(',') for p in ('stage','blob')):codec.stager.shape()
                if rep==0:
                    T.update(active=True,seed=seed,bank=None,cursor=[pause]*b,top=[[] for _ in range(b)],score_after=pause)
                else:T['active']=False
                if getattr(codec,'rotate',False):
                    pages=codec.all_pages
                    use=codec.host.numel()
                    if policy=='pad':use+=codec.pad_out
                    elif policy=='blob':use=active.big[1:].numel()
                    elif policy=='stage':use=codec.stager.cpu.numel()
                    part=(rep-1)%3 if rep else 1
                    off=((pages.numel()-use)*part//2)//4096*4096
                    segment=pages[off:off+use];codec.arena=segment
                    codec.host=segment[:codec.host.numel()].view_as(codec.host)
                    if policy=='pad':codec.pad_host=segment[codec.host.numel():]
                else:off=0
                m=codec.events();tick=stamp();codec.save(ls,side,policy,m);sent=stamp()
                if keep==1:e.abort_request([u for i,u in enumerate(ids) if i!=sel])
                if rep==0:
                    if active:
                        source=(active.big[slot+1:slot+2] if keep==1 else active.big[1:]).clone()
                    else:assert torch.equal(codec.host,codec.big.raw.cpu()),'archive mismatch'
                    assert torch.equal(side.host,side.raw.cpu()),'private buffer archive mismatch'
                    codec.wipe(ls,side,keep,slot);side.move(True)
                back=stamp();codec.restore(ls,side,slot,row,keep,policy,m)
                if rep==0:
                    side.raw.zero_();side.move(False)
                    assert torch.equal((side.raw[slot:slot+1] if keep==1 else side.raw).cpu(),side.host[slot:slot+1] if keep==1 else side.host),'restored KV/conv mismatch'
                    if active:
                        count=active.pending_count
                        actual=active.small[1:] if keep==1 else active.big[1:]
                        av=active.layout.views(actual.view(keep*48,-1));bv=active.layout.views(source.view(keep*48,-1))
                        for field in ['S','SC','GCUR','NPTR']+(['GB','UB','KB','KBS','UBS'] if count else []):
                            avv,bvv=av[field],bv[field]
                            if field in ['GB','UB','KB','KBS','UBS']:avv,bvv=avv[:,:,:count],bvv[:,:,:count]
                            assert torch.equal(avv,bvv),('restored PACE state',field)
                        del source
                # An event records the GPU boundary without forcing an intermediate host sync.
                restored=torch.cuda.Event(enable_timing=True);finish=torch.cuda.Event(enable_timing=True)
                if policy=='fused':codec.switch.mode=codec.switch.kernel='fused'
                restored.record();oo=e.step();finish.record();end=stamp()
                if policy=='fused':codec.switch.mode=codec.switch.kernel='cross'
                assert len(oo)==keep and not e.has_unfinished_requests()
                if rep==0:
                    choices=tuple((i,v[0]) for i,v in enumerate(T['top']) if v)
                    assert len(choices)==keep
                    # Replays of native kernels can have tie jitter; retain every observed decision.
                    gold.setdefault(keep,choices)
                    print('warm check',j,keep,policy,sum(x==y for x,y in zip(choices,gold[keep])),len(choices),flush=True)
                    T['active']=False
                else:
                    rows.append(dict(j=j,keep=keep,rep=rep,policy=policy,host_offset=off,save=(sent-tick)*1000,restore_next=(end-back)*1000,total=(sent-tick+end-back)*1000,
                        next_gpu=restored.elapsed_time(finish),profile=codec.profile(m),bytes=(active.big[1:].numel() if policy=='blob' else codec.pack_size())+side.host.numel()+(codec.pad_out if policy=='pad' else 0),
                        history=hashlib.sha256(str([v[:pause] for v in words]).encode()).hexdigest()))
                    writejson(out,rows)
        print('finished prompt',j,a.codec,b,pause,flush=True)
        del truth,roots,private,ss
    print('EQUAL_DONE',flush=True)

def order(layers,b):
    rr=[T['row_owner'][i] for i in range(b)];can=[None]*b
    for r,i in enumerate(layers[0]['mapping'].cpu().tolist()):can[i]=rr[r]
    return can,rr
if __name__=='__main__':main()
