"""Decode baseline using the authors' unchanged PACE SlotLayout.step and packed state."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'sq_source'/'src'))
from statequant.kernels.slots import SlotLayout
from statequant.quantizer import Quantizer
from live_fork import Fork,reorder
import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def init_packed(S,IDS,TIME,C,SC,GC,NP,STR:tl.constexpr,CS:tl.constexpr,SS:tl.constexpr,GS:tl.constexpr,NS:tl.constexpr,G:tl.constexpr,V:tl.constexpr):
    if tl.load(TIME)==0:
        b=tl.program_id(0);h=tl.program_id(1);part=tl.program_id(2)
        block=part//(128//G);group=part%(128//G);dv=block*V+tl.arange(0,V);k=group*G+tl.arange(0,G)
        src=tl.maximum(tl.load(IDS+b),0).to(tl.int64);dest=b+1
        x=tl.load(S+src*STR+(h*128+dv[:,None])*128+k[None,:]).to(tl.float32)
        sc=tl.maximum((tl.maximum(tl.max(tl.abs(x),1),1.e-8)/7.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
        code=(libdevice.rint(x/sc[:,None]).to(tl.int32)+8).to(tl.uint8)
        lo,hi=tl.split(tl.reshape(code,(V,G//2,2)))
        j=group*(G//2)+tl.arange(0,G//2)
        tl.store(C+dest*CS+(h*128+dv[:,None])*64+j[None,:],lo|(hi<<4))
        tl.store(SC+dest*SS+(h*128+dv)*(128//G)+group,sc)
        if part==0:
            tl.store(GC+dest*GS+h,0.);tl.store(NP+dest*NS+h,0)
class Pace(Fork):
    def __init__(self,mode):
        super().__init__(mode);m=int(mode.removeprefix('pace'))
        self.layout=SlotLayout(Quantizer(4,'k',64),48,16,128,128,m=m,buffer_bits=8)
    def __call__(self,native,**kw):
        x=kw['mixed_qkv'];b=len(x)
        if b not in (16,32):return native(**kw)
        al=kw['A_log'];key=(al.data_ptr(),b);dev=x.device;state=kw['initial_state'];ids=kw['ssm_state_indices']
        if key not in self.layers:
            blob=self.layout.alloc(b+1,device=dev)
            self.layers[key]=dict(blob=blob,v=self.layout.views(blob),state=state,time=torch.full((1,),-1,dtype=torch.int32,device=dev),
                bad=torch.zeros(1,dtype=torch.int32,device=dev),saved=torch.empty(b,dtype=torch.int32,device=dev),mapping=torch.empty(b,dtype=torch.int32,device=dev))
        s=self.layers[key];v=s['v'];reorder[(1,)](ids,s['saved'],s['time'],s['mapping'],s['bad'],b,2**29,num_warps=4)
        fields=[v[n] for n in ('S','SC','GCUR','NPTR')]
        init_packed[(b,48,32)](state,ids,s['time'],*fields,state.stride(0),*[z.stride(0) for z in fields],64,8,num_warps=4)
        q,k,val=x.split([2048,2048,6144],dim=-1)
        self.layout.step(v,(s['mapping']+1).contiguous(),q.reshape(b,16,128),k.reshape(b,16,128),val.reshape(b,48,128),kw['out'].view(b,48,128),128**-.5,
            gate=(kw['a'],kw['b'],al,kw['dt_bias']))
        return kw['out'],state
    @torch.inference_mode()
    def commit(self,b,count):
        for (p,n),s in self.layers.items():
            if n!=b:continue
            idx=s['mapping'][:count].long()
            result=self.layout.read(s['v'],(idx+1).int())
            s['state'].index_copy_(0,s['saved'][idx].long(),result.to(s['state'].dtype))
