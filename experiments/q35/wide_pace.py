"""Same author update and byte layout, with the one-time initializer removed from the steady graph."""
import torch,triton,triton.language as tl
from wide_persistent import PersistentPace
from wide_pace_init import init_packed
@triton.jit
def slot_map(IX,SAVED,LUT,DEST,POS,TIME,BAD,FIRST:tl.constexpr,B:tl.constexpr):
    j=tl.arange(0,B);phys=tl.load(IX+j)
    if FIRST:
        tl.store(SAVED+j,phys);tl.store(LUT+phys,j+1,mask=phys>0)
        tl.store(TIME,0);slot=j+1
    else:
        slot=tl.load(LUT+phys,mask=phys>0,other=0)
        v=tl.load(SAVED+tl.maximum(0,slot-1))
        if tl.min(((v==phys)&(slot>0)).to(tl.int32),0)==0:tl.store(BAD,1)
        tl.store(TIME,tl.load(TIME)+1)
    tl.store(DEST+j,slot);tl.store(POS+j,slot-1)
class FastPace(PersistentPace):
    def __init__(self,group):
        super().__init__(group)
        self.lut=torch.zeros((30,65536),device='cuda',dtype=torch.int32)
        self.dest=torch.empty((30,group),device='cuda',dtype=torch.int32)
        self.one=torch.ones((1,),device='cuda',dtype=torch.int32)
    def run(self,first,op,**kw):
        x=kw['mixed_qkv'];b=len(x)
        if b not in (1,self.group):return op(**kw)
        ptr=kw['A_log'].data_ptr();l=self.bykey.setdefault(ptr,len(self.bykey))
        d=self.layers.setdefault((ptr,b),self.pool[l,b]);v=d['v'];ix=kw['ssm_state_indices']
        if b==self.group:
            slot=self.dest[l]
            assert len(kw['initial_state'])<=self.lut.shape[1]
            slot_map[(1,)](ix,d['saved'],self.lut[l],slot,d['mapping'],d['time'],d['bad'],first,b)
            if first:
                src=kw['initial_state'];fs=[v[n] for n in ('S','SC','GCUR','NPTR')]
                init_packed[(b,32,32)](src,ix,d['time'],*fs,src.stride(0),*[u.stride(0) for u in fs],64,8,num_warps=4)
        else:slot=self.one
        q,k,val=x.split([2048,2048,4096],dim=-1)
        self.layout.step(v,slot,q.reshape(b,16,128),k.reshape(b,16,128),val.reshape(b,32,128),kw['out'].view(b,32,128),128**-.5,gate=(kw['a'],kw['b'],kw['A_log'],kw['dt_bias']))
        return kw['out'],kw['initial_state']
