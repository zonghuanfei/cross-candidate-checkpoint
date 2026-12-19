"""Cross-candidate archive of PACE's periodically folded base. Preserve every pending native update verbatim."""
import copy
import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
from factor_checkpoint import N,low_headers,factorize

@triton.jit
def read_packed(S,SC,slot,z,SS:tl.constexpr,CS:tl.constexpr):
    nibble=(tl.load(S+slot[:,None]*SS+z[None,:]//2).to(tl.int32)>>(4*(z[None,:]%2)))&15
    scale=tl.load(SC+slot[:,None]*CS+z[None,:]//64).to(tl.float32)
    return (nibble.to(tl.float32)-8.)*scale
@triton.jit
def pc_headers(S,SC,ROOT,TMP,SS:tl.constexpr,CS:tl.constexpr,B:tl.constexpr):
    z=tl.program_id(0)*64+tl.arange(0,64);slot=tl.arange(0,B).to(tl.int64)+1
    x=read_packed(S,SC,slot,z,SS,CS)-tl.load(ROOT+z)[None,:].to(tl.float32)
    lo=tl.min(x,0);hi=tl.max(x,0)
    tl.store(TMP+z,(hi+lo)*.5);tl.store(TMP+786432+z,(hi-lo)/3.)
@triton.jit
def pc_issue(S,SC,ROOT,F,C,SS:tl.constexpr,CS:tl.constexpr,B:tl.constexpr):
    tile=tl.program_id(0);z=tile*64+tl.arange(0,64);owner=tl.arange(0,B);slot=owner.to(tl.int64)+1
    x=read_packed(S,SC,slot,z,SS,CS)
    m,w=low_headers(F,z,2);p=tl.load(ROOT+z).to(tl.float32)
    code=tl.clamp(libdevice.rint((x-p[None,:]-m[None,:])/w[None,:]+1.5),0.,3.).to(tl.int32)
    a,b=tl.split(tl.reshape(code,(B,32,2)));first=a|(b<<2)
    a,b=tl.split(tl.reshape(first,(B,16,2)))
    tl.store(C+owner[:,None]*196608+tile*16+tl.arange(0,16)[None,:],(a|(b<<4)).to(tl.uint8))
@triton.jit
def pc_restore(F,C,ROOT,OWN,S,SC,SS:tl.constexpr,CS:tl.constexpr):
    tile=tl.program_id(0);row=tl.program_id(1);owner=tl.load(OWN+row);slot=row.to(tl.int64)+1
    z=tile*512+tl.arange(0,512)
    code=(tl.load(C+owner*196608+z//4).to(tl.int32)>>((z%4)*2))&3
    m,step=low_headers(F,z,2)
    x=tl.reshape(tl.load(ROOT+z).to(tl.float32)+m+(code.to(tl.float32)-1.5)*step,(8,64))
    sc=tl.maximum((tl.maximum(tl.max(tl.abs(x),1),1.e-8)/7.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    q=tl.clamp(libdevice.rint(x/sc[:,None])+8.,1.,15.).to(tl.int32)
    low,high=tl.split(tl.reshape(q,(256,2)))
    tl.store(S+slot*SS+tile*256+tl.arange(0,256),(low|(high<<4)).to(tl.uint8))
    tl.store(SC+slot*CS+tile*8+tl.arange(0,8),sc)
class Codec:
    def __init__(self,base,pace):
        for k in ('b','bytes','raw','fields','join','temp'):setattr(self,k,getattr(base,k))
        self.pace=pace
    def encode(self,l,s,idx,root):
        v=self.pace.pool[l,self.b]['v'];a=v['S'];sc=v['SC'];c,f=self.fields
        pc_headers[(N//64,)](a,sc,root,self.temp,a.stride(0),sc.stride(0),self.b,num_warps=4)
        factorize[(96,)](self.temp,f[l],2,True,num_warps=8)
        pc_issue[(N//64,)](a,sc,root,f[l],c[l],a.stride(0),sc.stride(0),self.b,num_warps=4)
    def restore(self,l,s,own,idx,root):
        v=self.pace.pool[l,self.b]['v'];a=v['S'];sc=v['SC'];c,f=self.fields
        pc_restore[(N//512,self.b)](f[l],c[l],root,own,a,sc,a.stride(0),sc.stride(0),num_warps=4)
class PaceCross:
    def __init__(self,arc):
        self.t=copy.copy(arc.cross);self.p=arc.ctl.pace;self.host=arc.packed.host;self.b=self.p.group
        self.t.big=Codec(arc.cross.big.base,self.p);self.t.small=Codec(arc.cross.small,self.p)
    def save(self,ls,side):
        t=self.t;t.save(ls,side,'chunk',t.events())
        with torch.cuda.stream(t.copy):self.p.transfer(self.host,self.b,0,True,skip_core=True)
        return t.pack_size()+side.raw.numel()+self.p.tail_width*self.b*48
    def restore(self,ls,side,keep,slot,row):
        t=self.t;t.restore(ls,side,slot,row,keep,'chunk',t.events())
        with torch.cuda.stream(t.copy):self.p.transfer(self.host,keep,slot,False,skip_core=True)
        torch.cuda.current_stream().wait_stream(t.copy)
