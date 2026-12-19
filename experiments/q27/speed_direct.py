from speed_direct_kernels import byte_headers,byte_issue,byte_four,byte_refine
from factor_checkpoint import factorize,low_headers,N
import triton,triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def to_active(F,C,ROOT,OWN,IDS,Q,A,KIND:tl.constexpr):
    tile=tl.program_id(0);b=tl.program_id(1)
    owner=tl.load(OWN+b);slot=tl.load(IDS+b).to(tl.int64)
    z=tile*512+tl.arange(0,512)
    if KIND==4:
        code=(tl.load(C+owner*393216+z//2).to(tl.int32)>>((z%2)*4))&15
        sc=tl.load(F+owner*12288+z//64).to(tl.float32)
        y=(-sc*8.)+code.to(tl.float32)*sc
    else:
        stride:tl.constexpr=245760 if KIND==3 else 196608
        buf=C+owner*stride
        code=(tl.load(buf+z//4).to(tl.int32)>>((z%4)*2))&3
        m,step=low_headers(F,z,2)
        if KIND==3:
            head=tile//32
            if head%2==1:
                bit=(tl.load(buf+196608+(head//2)*2048+(z%16384)//8).to(tl.int32)>>(z%8))&1
                code=code|(bit<<2)
            levels=tl.where(head%2==1,7.,3.)
            step=step*(3./levels)
        else:
            levels=3.
        y=tl.load(ROOT+z).to(tl.float32)+m+(code.to(tl.float32)-levels*.5)*step
    y=tl.reshape(y.to(tl.float16).to(tl.float32),(4,128))
    scale=tl.maximum(tl.max(tl.abs(y),1)/127.,1.e-16)
    tl.store(A+slot*6144+tile*4+tl.arange(0,4),scale)
    tl.store(Q+slot*786432+z,tl.reshape(libdevice.rint(y/scale[:,None]).to(tl.int8),(512,)))
class Direct:
    def __init__(self,base,live,kind):
        self.base=base;self.live=live;self.kind=kind
        self.b=base.b;self.join=base.join;self.bytes=base.bytes;self.fields=base.fields;self.raw=base.raw
    def encode(self,l,s,ix,root):
        q=self.live.q[l];a=self.live.scale[l];c,f=self.fields
        if self.kind=='sym4':
            byte_four[(N//512,self.b)](q,a,ix,root,c[l],f[l],q.stride(0),4,False,True,8,num_warps=4)
        else:
            tmp=self.base.temp
            byte_headers[(N//64,)](q,a,ix,root,tmp,q.stride(0),self.b,num_warps=4)
            factorize[(96,)](tmp,f[l],2,True,num_warps=8)
            if self.kind=='cross':byte_issue[(N//64,)](q,a,ix,root,f[l],c[l],q.stride(0),self.b,2,num_warps=4)
            else:byte_refine[(N//64,)](q,a,ix,root,f[l],c[l],q.stride(0),self.b,num_warps=4)
    def restore(self,l,s,own,ix,root):
        c,f=self.fields
        to_active[(N//512,len(own))](f[l],c[l],root,own,ix,self.live.q[l],self.live.scale[l],{'cross':2,'refine':3,'sym4':4}[self.kind],num_warps=4)
