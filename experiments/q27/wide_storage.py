import torch,triton,triton.language as tl
from speed_byte_kernel import byte_step
from types import SimpleNamespace
_storage=None
def arena(b):
    global _storage
    if _storage is None:_storage=torch.zeros((48,b+1,48,128,128),device='cuda',dtype=torch.int8)
    return _storage
@triton.jit
def slots(IX,LUT,OWN,B:tl.constexpr):
    i=tl.arange(0,B);x=tl.load(IX+i)
    tl.store(OWN+i,x);tl.store(LUT+x,i+1,mask=x>0)
class Byte:
    def __init__(self,b):
        self.b=b;self.q=arena(b)
        self.scale=torch.empty((48,b+1,48,128),device='cuda')
        self.ix=torch.arange(1,b+1,device='cuda',dtype=torch.int32)
        self.owners=torch.empty((48,b),device='cuda',dtype=torch.int32)
        self.lut=torch.zeros((48,65536),device='cuda',dtype=torch.int32)
        self.order={}
    def run(self,seed,op,**kw):
        x=kw['mixed_qkv'];b=len(x)
        if b!=self.b:return op(**kw)
        i=self.order.setdefault(kw['A_log'].data_ptr(),len(self.order));a=kw['a'];beta=kw['b']
        state=kw['initial_state'];ids=kw['ssm_state_indices'];q=self.q[i];sc=self.scale[i]
        if seed:slots[(1,)](ids,self.lut[i],self.owners[i],b)
        src=state if seed else q
        byte_step[(4,b*48)](x,a,beta,kw['A_log'],kw['dt_bias'],kw['out'],src,q,ids,self.lut[i],
          sc,sc,sc,sc,seed,False,False,kw['scale'],x.stride(0),a.stride(0),beta.stride(0),src.stride(0),q.stride(0),
          ids.stride(0),16,48,128,128,128,32,20.,kw.get('use_qk_l2norm_in_kernel',False),False,num_warps=1,num_stages=3)
        return kw['out'],state
    def layers(self,ls):
        return [dict(v,saved=self.ix) for v in ls]
