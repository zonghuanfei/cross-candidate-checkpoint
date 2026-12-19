"""Real 2-bit within-branch groups of 32 with two private FP16 header parameters per group."""
import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
from factor_checkpoint import N
@triton.jit
def pack(S,IDX,P,C,H,STR:tl.constexpr):
    tile=tl.program_id(0);b=tl.program_id(1);rows=tile*4+tl.arange(0,4);z=rows[:,None]*32+tl.arange(0,32)[None,:]
    slot=tl.load(IDX+b).to(tl.int64)
    x=tl.load(S+slot*STR+z).to(tl.float32)-tl.load(P+z).to(tl.float32)
    lo=tl.min(x,1);hi=tl.max(x,1)
    mid=((lo+hi)*.5).to(tl.float16).to(tl.float32)
    step=tl.maximum(((hi-lo)/3.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    h=b*49152+rows*2;tl.store(H+h,mid);tl.store(H+h+1,step)
    q=tl.minimum(3.,tl.maximum(0.,libdevice.rint((x-mid[:,None])/step[:,None]+1.5))).to(tl.int32)
    a,c=tl.split(tl.reshape(q,(4,16,2)));ac=a|(c<<2);a,c=tl.split(tl.reshape(ac,(4,8,2)))
    tl.store(C+b*196608+rows[:,None]*8+tl.arange(0,8)[None,:],(a|(c<<4)).to(tl.uint8))
@triton.jit
def restore(C,H,P,OWNER,IDX,S,STR:tl.constexpr):
    z=tl.program_id(0)*512+tl.arange(0,512);j=tl.program_id(1);b=tl.load(OWNER+j);slot=tl.load(IDX+j).to(tl.int64)
    q=(tl.load(C+b*196608+z//4).to(tl.int32)>>((z%4)*2))&3
    h=b*49152+z//32*2;mid=tl.load(H+h).to(tl.float32);step=tl.load(H+h+1).to(tl.float32)
    y=(q.to(tl.float32)-1.5)*step+mid;tl.store(S+slot*STR+z,tl.load(P+z).to(tl.float32)+y)
class Row:
    def __init__(self,b,tag,L=48):
        self.b=b;self.tag=tag;self.join=False;code=b*N//4;self.bytes=code+b*N//32*4
        self.raw=torch.empty((L,self.bytes),dtype=torch.uint8,device='cuda');self.fields=[self.raw[:,:code],self.raw[:,code:].view(torch.float16)]
    def encode(self,l,state,ix,root):
        c,h=self.fields;pack[(N//128,self.b)](state,ix,root,c[l],h[l],state.stride(0),num_warps=4)
    def restore(self,l,state,owners,ix,root):
        c,h=self.fields;restore[(N//512,len(owners))](c[l],h[l],root,owners,ix,state,state.stride(0),num_warps=4)
if __name__=='__main__':
    from abl2026_codec import row_round
    torch.manual_seed(92)
    b=32;root=torch.randn((48,128,128),device='cuda',dtype=torch.bfloat16);ids=torch.arange(1,b+1,device='cuda',dtype=torch.int32)
    s=torch.randn((b+1,48,128,128),device='cuda'); truth=s.clone();row_round(truth,ids,root)
    c=Row(b,'row',1);c.encode(0,s,ids,root);s.zero_();c.restore(0,s,ids-1,ids,root)
    err=(s[1:]-truth[1:]).abs(); print('packed float agreement',float((err==0).float().mean()),'mean absolute diff',float(err.mean()),'bytes',c.raw.numel(),flush=True)
    assert float((err!=0).float().mean())<1e-5 and c.bytes==b*N*3//8
