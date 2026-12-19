"""Two 2D low-rank headers referenced to the retained ancestor. Only the requested codes are needed at restore."""
from checkpoint_gpu import N
import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def headers(S,IDS,PARENT,TMP,STR:tl.constexpr,B:tl.constexpr):
    g=tl.program_id(0);z=g*64+tl.arange(0,64);b=tl.arange(0,B)
    slot=tl.maximum(tl.load(IDS+b),0).to(tl.int64)
    p=tl.load(PARENT+z).to(tl.float32)
    x=tl.load(S+slot[:,None]*STR+z[None,:]).to(tl.float32)-p[None,:]
    lo=tl.min(x,0);hi=tl.max(x,0)
    tl.store(TMP+z,(hi+lo)*.5);tl.store(TMP+524288+z,(hi-lo)/3.)
@triton.jit
def factorize(TMP,F,R:tl.constexpr,POWER:tl.constexpr):
    layer=tl.program_id(0);v=tl.arange(0,128);k=tl.arange(0,128)
    x=tl.load(TMP+layer*16384+v[:,None]*128+k[None,:]).to(tl.float32)
    for j in tl.static_range(R):
        row=tl.argmax(tl.sum(x*x,1),0)
        right=tl.sum(tl.where(v[:,None]==row,x,0.),0)
        if POWER:
            left0=tl.sum(x*right[None,:],1)
            right=tl.sum(left0[:,None]*x,0)
        norm=tl.sqrt(tl.sum(right*right,0));right=right/tl.maximum(norm,1.e-14)
        left=tl.sum(x*right[None,:],1)
        tl.store(F+(layer*R+j)*256+v,left);tl.store(F+(layer*R+j)*256+128+k,right)
        x-=left[:,None]*right[None,:]
@triton.jit
def low_headers(F,z,R:tl.constexpr):
    h=z//16384;v=(z%16384)//128;k=z%128
    mid=tl.full(z.shape,0,tl.float32);step=tl.full(z.shape,0,tl.float32)
    for i in tl.static_range(R):
        l=tl.load(F+(h*R+i)*256+v).to(tl.float32);r=tl.load(F+(h*R+i)*256+128+k).to(tl.float32)
        ls=tl.load(F+((32+h)*R+i)*256+v).to(tl.float32);rs=tl.load(F+((32+h)*R+i)*256+128+k).to(tl.float32)
        mid=tl.fma(l,r,mid);step=tl.fma(ls,rs,step)
    return mid,tl.maximum(step,5.960464477539063e-8)
@triton.jit
def issue(S,IDS,PARENT,F,C,STR:tl.constexpr,B:tl.constexpr,R:tl.constexpr):
    row=tl.program_id(0);z=row*64+tl.arange(0,64);b=tl.arange(0,B);ids=tl.maximum(tl.load(IDS+b),0).to(tl.int64)
    x=tl.load(S+ids[:,None]*STR+z[None,:]).to(tl.float32)
    m,g=low_headers(F,z,R);p=tl.load(PARENT+z).to(tl.float32)
    q=tl.minimum(3.,tl.maximum(0.,libdevice.rint((x-p[None,:]-m[None,:])/g[None,:]+1.5))).to(tl.int32)
    a,c=tl.split(tl.reshape(q,(B,32,2)));ac=a|(c<<2);a,c=tl.split(tl.reshape(ac,(B,16,2)))
    tl.store(C+b[:,None]*131072+row*16+tl.arange(0,16)[None,:],(a|(c<<4)).to(tl.uint8))
@triton.jit
def reload(F,C,PARENT,OWN,IDX,S,STR:tl.constexpr,R:tl.constexpr):
    block=tl.program_id(0);w=tl.program_id(1);z=block*512+tl.arange(0,512);owner=tl.load(OWN+w);dest=tl.load(IDX+w).to(tl.int64)
    q=(tl.load(C+owner*131072+z//4).to(tl.int32)>>((z%4)*2))&3
    m,step=low_headers(F,z,R);p=tl.load(PARENT+z).to(tl.float32)
    tl.store(S+dest*STR+z,p+m+(q.to(tl.float32)-1.5)*step,mask=dest>0)
class FactorCheckpoint:
    def __init__(self,b,tag,L=1):
        self.b=b;self.tag=tag;self.join=True;self.rank=int(tag[-1]);self.power='power' in tag
        first=b*N//4;factors=2*32*self.rank*256
        self.bytes=first+2*factors;self.raw=torch.empty((L,self.bytes),dtype=torch.uint8,device='cuda')
        self.fields=[self.raw[:,:first],self.raw[:,first:].view(torch.float16)]
        self.temp=torch.empty(2*N,device='cuda',dtype=torch.float32)
    def encode(self,l,s,idx,root):
        c,f=self.fields;headers[(N//64,)](s,idx,root,self.temp,s.stride(0),self.b,num_warps=4)
        factorize[(64,)](self.temp,f[l],self.rank,self.power,num_warps=8)
        issue[(N//64,)](s,idx,root,f[l],c[l],s.stride(0),self.b,self.rank,num_warps=4)
    def restore(self,l,s,owner,idx,root):
        c,f=self.fields;reload[(N//512,len(owner))](f[l],c[l],root,owner,idx,s,s.stride(0),self.rank,num_warps=4)
