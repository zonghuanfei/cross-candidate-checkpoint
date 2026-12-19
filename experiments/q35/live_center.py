"""Packed per-head coefficients with a shared evolving residual or calibrated independent projection."""
import torch,triton,triton.language as tl
from pathlib import Path
from live_fork import Fork,reorder
from frontier_kernel import common_tc
from center_kernel import features,shared
R=Path(__file__).resolve().parent
@triton.jit
def boot_c(STATE,IDS,U,INIT,TIME,RK:tl.constexpr,STR:tl.constexpr):
    if tl.load(TIME)==0:
        h=tl.program_id(0);v=tl.program_id(1)*16+tl.arange(0,16);k=tl.arange(0,128);r=tl.arange(0,RK)
        slot=tl.maximum(tl.load(IDS),0);s=tl.load(STATE+slot*STR+(h*128+v[:,None])*128+k[None,:]).to(tl.bfloat16)
        u=tl.load(U+(h*128+k[:,None])*RK+r[None,:]);c=tl.dot(s,u)
        tl.store(INIT+(h*128+v[:,None])*RK+r[None,:],c)
@triton.jit
def boot_a(STATE,IDS,U,INIT,TIME,A,RK:tl.constexpr,STR:tl.constexpr):
    if tl.load(TIME)==0:
        h=tl.program_id(0);v=tl.program_id(1)*16+tl.arange(0,16);k=tl.program_id(2)*32+tl.arange(0,32);r=tl.arange(0,RK)
        slot=tl.maximum(tl.load(IDS),0);s=tl.load(STATE+slot*STR+(h*128+v[:,None])*128+k[None,:]).to(tl.float32)
        u=tl.load(U+(h*128+k[:,None])*RK+r[None,:]);c=tl.load(INIT+(h*128+v[:,None])*RK+r[None,:])
        tl.store(A+(h*128+v[:,None])*128+k[None,:],s-tl.dot(c,tl.trans(u)))
@triton.jit
def private_packed(X,C,P,BASE,G,KK,MEAS,OUT,OFF,RANK,MAP,TIME,INIT,B:tl.constexpr,RR:tl.constexpr,TOTAL:tl.constexpr,V:tl.constexpr,MODE:tl.constexpr,CAP:tl.constexpr):
    z=tl.program_id(0);h=z%48;b=z//48;slot=tl.load(MAP+b);off=tl.load(OFF+h);rank=tl.load(RANK+h)
    v=tl.program_id(1)*V+tl.arange(0,V);r=tl.arange(0,RR);loc=(slot*TOTAL+off)*128+v[:,None]*rank+r[None,:]
    if tl.load(TIME)==0:c=tl.load(INIT+(h*128+v[:,None])*RR+r[None,:],mask=r[None,:]<rank,other=0.).to(tl.float32)
    else:c=tl.load(C+loc,mask=r[None,:]<rank,other=0.).to(tl.float32)
    qp=tl.load(P+z*2*RR+r).to(tl.float32);kp=tl.load(P+(z*2+1)*RR+r).to(tl.float32)
    alpha=tl.load(G+(h*B+b)*2);beta=tl.load(G+(h*B+b)*2+1);kq=tl.load(KK+h*B+b)
    rq=tl.sum(c*qp[None,:],1);rk=tl.sum(c*kp[None,:],1)
    if MODE!=0:
        rq+=tl.load(BASE+z*256+v);rk+=tl.load(BASE+z*256+128+v)
    vv=tl.load(X+b*10240+4096+h*128+v).to(tl.float32);u=beta*(vv-alpha*rk)
    if MODE!=0:tl.store(MEAS+(h*B+b)*128+v,u)
    if MODE==0 and CAP>0:
        rho=tl.sum(kp*kp,0);u*=tl.minimum(CAP,1./tl.maximum(rho,1.e-6));kq=tl.sum(kp*qp,0)
    tl.store(C+loc,alpha*c+u[:,None]*kp[None,:],mask=r[None,:]<rank)
    tl.store(OUT+z*128+v,alpha*rq+u*kq)
@triton.jit
def emit_state(A,C,U,OFF,RANK,MAP,SAVED,KEEP,STATE,TOT:tl.constexpr,RR:tl.constexpr,STR:tl.constexpr,MODE:tl.constexpr):
    h=tl.program_id(0);owner=tl.load(KEEP+tl.program_id(1));slot=tl.load(MAP+owner);dest=tl.load(SAVED+slot).to(tl.int64)
    v=tl.program_id(2)//4*16+tl.arange(0,16);k=tl.program_id(2)%4*32+tl.arange(0,32);r=tl.arange(0,RR)
    off=tl.load(OFF+h);rk=tl.load(RANK+h);loc=(slot*TOT+off)*128+v[:,None]*rk+r[None,:]
    c=tl.load(C+loc,mask=r[None,:]<rk,other=0.);u=tl.load(U+(h*128+k[:,None])*RR+r[None,:])
    y=tl.dot(c,tl.trans(u))
    if MODE:y+=tl.load(A+(h*128+v[:,None])*128+k[None,:])
    tl.store(STATE+dest*STR+(h*128+v[:,None])*128+k[None,:],y,mask=dest>0)
class Center(Fork):
    def __init__(self,mode):
        super().__init__(mode);self.learned=torch.load(R/'bases.pt',map_location='cpu',weights_only=True);self.current_layer=None;self.tables={}
        self.r=int(''.join(c for c in mode if c.isdigit()));self.coupled=mode.startswith(('center','represent'));self.hra=mode.startswith('spare')
        self.kind=1 if mode.startswith('center') else 2 if mode.startswith('represent') else 0
    def build_table(self,b):
        target=self.r
        # Equal persistent bytes including the shared BF16 residual. Give SPARE the extra dimensions.
        if self.hra:target+=128//b
        ids=sorted(self.learned)
        if self.hra:
            e=torch.stack([self.learned[i]['energies'] for i in ids]);e=e/e.sum(-1,keepdim=True).clamp_min(1e-10)
            rk=torch.full(e.shape[:2],8,dtype=torch.int32);pool=e[:,:,8:96].contiguous();take=(target-8)*len(ids)*48
            cut=torch.topk(pool.flatten(),take).indices;ix=cut//88
            rk.view(-1).add_(torch.bincount(ix,minlength=rk.numel()).int())
        else:rk=torch.full((len(ids),48),target,dtype=torch.int32)
        assert int(rk.sum())==target*len(ids)*48
        res={}
        for j,l in enumerate(ids):
            rank=rk[j];mx=max(16,triton.next_power_of_2(int(rank.max())));arr=self.learned[l]['key' if self.hra else 'dev'][:,:,:mx].clone()
            arr*=((torch.arange(mx)[None,:]<rank[:,None])[:,None,:])
            res[l]=dict(U=arr.contiguous().cuda(),rank=rank.cuda(),offset=(rank.cumsum(0)-rank).int().cuda(),R=mx,total=int(rank.sum()))
        self.tables[b]=res
    def __call__(self,native,**kw):
        x=kw['mixed_qkv'];b=len(x)
        if b not in (16,32):return native(**kw)
        if b not in self.tables:self.build_table(b)
        l=self.current_layer;tb=self.tables[b][l];al=kw['A_log'];bi=kw['dt_bias'];state=kw['initial_state'];ids=kw['ssm_state_indices'];key=(al.data_ptr(),b);rr=tb['R'];total=tb['total'];dev=x.device
        if key not in self.layers:
            def z(shape,dt):return torch.empty(shape,dtype=dt,device=dev)
            C=z((b,total*128),torch.bfloat16);M=z((48,128,128),torch.bfloat16) if self.kind else C
            self.layers[key]=dict(C=C,A=M,init=z((48,128,rr),torch.bfloat16),base=z((b,48,2,128),torch.float32) if self.kind else C,
                p=z((b,48,2,rr),torch.bfloat16),e=z((48,b,128),torch.bfloat16) if self.kind else C,delta=z((48,b,128),torch.bfloat16) if self.kind else C,
                gates=z((48,b,2),torch.float32),kq=z((48,b),torch.float32),time=torch.full((1,),-1,dtype=torch.int32,device=dev),bad=torch.zeros(1,dtype=torch.int32,device=dev),
                mapping=z((b,),torch.int32),saved=z((b,),torch.int32),state=state,tb=tb)
        s=self.layers[key];self.hits[b]=self.hits.get(b,0)+1
        reorder[(1,)](ids,s['saved'],s['time'],s['mapping'],s['bad'],b,2**29,num_warps=4)
        x=x.contiguous();U=tb['U']
        boot_c[(48,8)](state,ids,U,s['init'],s['time'],rr,state.stride(0),num_warps=4,num_stages=1)
        if self.kind:
            boot_a[(48,8,4)](state,ids,U,s['init'],s['time'],s['A'],rr,state.stride(0),num_warps=4,num_stages=1)
            common_tc[(48,b//8,4)](x,s['A'],s['base'],b,8,16,32,num_warps=4,num_stages=1)
        features[(48,b//16)](x,kw['a'].contiguous(),kw['b'].contiguous(),al,bi,U,s['p'],s['e'],s['gates'],s['kq'],b,rr,16,bool(self.kind),num_warps=4,num_stages=1)
        private_packed[(b*48,8)](x,s['C'],s['p'],s['base'],s['gates'],s['kq'],s['delta'],kw['out'],tb['offset'],tb['rank'],s['mapping'],s['time'],s['init'],b,rr,total,16,self.kind,2. if self.hra else 0.,num_warps=4)
        if self.kind:shared[(48,4,4)](s['A'],s['delta'],s['e'],s['gates'],b,32,self.kind,num_warps=4,num_stages=1)
        return kw['out'],state
    @torch.inference_mode()
    def commit(self,b,how_many):
        which=torch.arange(how_many,device='cuda',dtype=torch.int32)
        for (key,n),s in self.layers.items():
            if n!=b:continue
            tb=s['tb'];state=s['state']
            emit_state[(48,how_many,32)](s['A'],s['C'],tb['U'],tb['offset'],tb['rank'],s['mapping'],s['saved'],which,state,tb['total'],tb['R'],state.stride(0),self.kind,num_warps=4,num_stages=1)
