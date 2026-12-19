"""Dense half-precision absolute per-position min/max headers on ancestor residuals; same level assignment as rank two."""
import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
from factor_checkpoint import FactorCheckpoint,low_headers,N
@triton.jit
def dense_pack(S,I,P,C,H,STR:tl.constexpr,B:tl.constexpr):
    tile=tl.program_id(0); z=tile*64+tl.arange(0,64); b=tl.arange(0,B)
    ids=tl.load(I+b).to(tl.int64);p=tl.load(P+z).to(tl.float32)
    x=tl.load(S+ids[:,None]*STR+z[None,:]).to(tl.float32)-p[None,:]
    lo=tl.min(x,0);hi=tl.max(x,0)
    m=((hi+lo)*.5).to(tl.float16).to(tl.float32); w=tl.maximum(((hi-lo)/3.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    tl.store(H+z,m);tl.store(H+786432+z,w)
    q=tl.minimum(3.,tl.maximum(0.,libdevice.rint((x-m[None,:])/w[None,:]+1.5))).to(tl.int32)
    a,c=tl.split(tl.reshape(q,(B,32,2)));ac=a|(c<<2);a,c=tl.split(tl.reshape(ac,(B,16,2)))
    tl.store(C+b[:,None]*196608+tile*16+tl.arange(0,16)[None,:],(a|(c<<4)).to(tl.uint8))
@triton.jit
def dense_restore(C,H,P,OWN,I,S,STR:tl.constexpr):
    z=tl.program_id(0)*512+tl.arange(0,512);j=tl.program_id(1);b=tl.load(OWN+j);i=tl.load(I+j).to(tl.int64)
    q=(tl.load(C+b*196608+z//4).to(tl.int32)>>((z%4)*2))&3
    p=tl.load(P+z).to(tl.float32);m=tl.load(H+z).to(tl.float32);w=tl.load(H+786432+z).to(tl.float32)
    tl.store(S+i*STR+z,p+m+(q.to(tl.float32)-1.5)*w,mask=i>0)
class Dense:
    def __init__(self,b,tag,L=48):
        self.b=b;self.tag=tag;self.join=True;code=b*N//4;self.bytes=code+4*N
        self.raw=torch.empty((L,self.bytes),dtype=torch.uint8,device='cuda')
        self.fields=[self.raw[:,:code],self.raw[:,code:].view(torch.float16)]
    def encode(self,l,s,idx,root):
        c,h=self.fields;dense_pack[(N//64,)](s,idx,root,c[l],h[l],s.stride(0),self.b,num_warps=4)
    def restore(self,l,s,owner,idx,root):
        c,h=self.fields;dense_restore[(N//512,len(owner))](c[l],h[l],root,owner,idx,s,s.stride(0),num_warps=4)
@triton.jit
def mixed_round(S,I,P,F,GROUP,STR:tl.constexpr):
    z=tl.program_id(0)*512+tl.arange(0,512);b=tl.program_id(1);idx=tl.load(I+b).to(tl.int64)
    g=tl.load(GROUP+b);p=tl.load(P+z).to(tl.float32);x=tl.load(S+idx*STR+z).to(tl.float32)-p
    m,w=low_headers(F+g*49152,z,2)
    q=tl.minimum(3.,tl.maximum(0.,libdevice.rint((x-m)/w+1.5)))
    tl.store(S+idx*STR+z,p+m+(q-1.5)*w)
def row_round(s,ix,root):
    truth=s.index_select(0,ix.long())
    d=(truth-root.reshape(truth.shape[1:]).float()).reshape(-1,len(ix))
    lo,hi=torch.aminmax(d,dim=1,keepdim=True)
    mid=((hi+lo)*.5).half().float();w=((hi-lo)/3).half().float().clamp_min_(2**-24)
    q=((d-mid)/w+1.5).round_().clamp_(0,3)
    out=root.reshape(truth.shape[1:]).float()+((q-1.5)*w+mid).view_as(truth)
    s.index_copy_(0,ix.long(),out)
