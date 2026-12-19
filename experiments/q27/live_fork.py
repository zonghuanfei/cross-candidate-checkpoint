"""Fixed homogeneous fork batches in an isolated vLLM. The scheduler declares each new fork."""
from frontier_kernel import allocate,step
import torch,triton,triton.language as tl
@triton.jit
def reorder(IDS,SAVED,TIME,MAP,INVALID,B:tl.constexpr,M:tl.constexpr):
    r=tl.arange(0,B);x=tl.load(IDS+r);t=tl.load(TIME)
    if t<0:
        tl.store(SAVED+r,x);tl.store(MAP+r,r);tl.store(TIME,0)
    else:
        old=tl.load(SAVED+r);match=x[:,None]==old[None,:]
        win=tl.sum(tl.where(match,r[None,:],0),1);present=tl.sum(match.to(tl.int32),1)
        if tl.min(present,0)!=1:tl.store(INVALID,1)
        if t>=M-1:tl.store(INVALID,1)
        tl.store(MAP+r,tl.minimum(win,B-1));tl.store(TIME,tl.minimum(t+1,M-1))
@triton.jit
def seed(S,IDS,RT,TIME,STRIDE:tl.constexpr):
    if tl.load(TIME)==0:
        h=tl.program_id(0);t=tl.program_id(1)*1024+tl.arange(0,1024)
        first=tl.maximum(tl.load(IDS),0)
        tl.store(RT+h*16384+t,tl.load(S+first*STRIDE+h*16384+t))
@triton.jit
def export_states(ROOT,K,U,LG,TIME,MAP,IDS,WHICH,OUT,STRIDE:tl.constexpr,M:tl.constexpr,NT:tl.constexpr,BB:tl.constexpr):
    h=tl.program_id(0);owner=tl.load(WHICH+tl.program_id(1));v=tl.program_id(2)//8*16+tl.arange(0,16);d=tl.program_id(2)%8*16+tl.arange(0,16)
    slot=tl.load(MAP+owner);dest=tl.load(IDS+slot).to(tl.int64);t=tl.load(TIME);log=tl.load(LG+(slot*48+h)*M+t)
    s=tl.load(ROOT+(h*128+v[:,None])*128+d[None,:]).to(tl.float32)*tl.exp2(log)
    for i in range(0,tl.cdiv(t+1,16)):
        ix=i*16+tl.arange(0,16);ok=ix<=t
        kk=tl.load(K+((slot*16+h//3)*M+ix[:,None])*128+d[None,:],mask=ok[:,None],other=0.)
        uu=tl.load(U+((slot*48+h)*M+ix[:,None])*128+v[None,:],mask=ok[:,None],other=0.)
        lg=tl.load(LG+(slot*48+h)*M+ix,mask=ok,other=log);wt=tl.where(ok,tl.exp2(log-lg),0.)
        s+=tl.dot(tl.trans((uu.to(tl.float32)*wt[:,None]).to(tl.bfloat16)),kk.to(tl.bfloat16))
    tl.store(OUT+dest*STRIDE+(h*128+v[:,None])*128+d[None,:],s,mask=dest>0)
class Fork:
    def __init__(self,mode,cap=96):
        self.mode=mode;self.cap=cap;self.layers={};self.hits={}
    @torch.inference_mode()
    def reset(self):
        for v in self.layers.values():v['time'].fill_(-1);v['bad'].zero_()
    def __call__(self,native,**kw):
        x=kw['mixed_qkv'];b=len(x)
        if self.mode in ('native','native16','native_repeat') or b not in (16,32):return native(**kw)
        al=kw['A_log'];state=kw['initial_state'];ids=kw['ssm_state_indices'];dest=kw['out'];key=(al.data_ptr(),b);dev=x.device
        if key not in self.layers:
            history=torch.float32 if self.mode=='precise' else torch.float16 if self.mode=='half' else torch.bfloat16
            buf=allocate(b,self.cap,dtype=history,device=dev)
            self.layers[key]=dict(buf=buf,root=torch.empty(48,128,128,device=dev,dtype=history),time=torch.full((1,),-1,device=dev,dtype=torch.int32),
                bad=torch.zeros(1,device=dev,dtype=torch.int32),saved=torch.empty(b,device=dev,dtype=torch.int32),mapping=torch.empty(b,device=dev,dtype=torch.int32),state=state,ids=ids)
        s=self.layers[key];self.hits[b]=self.hits.get(b,0)+1
        reorder[(1,)](ids,s['saved'],s['time'],s['mapping'],s['bad'],b,self.cap,num_warps=4)
        seed[(48,16)](state,ids,s['root'],s['time'],state.stride(0),num_warps=4)
        step(x.contiguous(),kw['a'].contiguous(),kw['b'].contiguous(),al,kw['dt_bias'],s['root'],s['buf'],s['time'],'tc' if self.mode=='half' else self.mode,8,32,32,idx=s['mapping'],dst=dest)
        return dest,state
    @torch.inference_mode()
    def validate(self,b,full=False):
        found=[v for (k,n),v in self.layers.items() if n==b]
        assert len(found)==48,len(found)
        times=[int(s['time'].item()) for s in found];bad=[int(s['bad'].item()) for s in found]
        assert not any(bad) and len(set(times))==1,(bad,times)
        if full:
            mx=0.;rel=0.
            for s in found:
                ids=s['saved'].long();z=s['state'].index_select(0,ids);d=(z-z[0]).float()
                mx=max(mx,float(d.abs().max()));rel=max(rel,float(d.flatten(1).norm(dim=1).max()/z[0].float().norm().clamp_min(1e-12)))
            return times[0],mx,rel
        return times[0],None,None
    @torch.inference_mode()
    def commit(self,b,how_many):
        which=torch.arange(how_many,device='cuda',dtype=torch.int32)
        for (k,n),s in self.layers.items():
            if n!=b:continue
            _,keys,ups,logs,_=s['buf'];raw=s['state']
            # Current/request order and canonical log order are the same at save time; remap back to named physical slots.
            export_states[(48,how_many,64)](s['root'],keys,ups,logs,s['time'],s['mapping'],s['saved'],which,raw,raw.stride(0),self.cap,16,b,num_warps=4,num_stages=1)
