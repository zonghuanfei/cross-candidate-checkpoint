"""Within one genuine B-wide decode, store a separate two-bit codebook for each consecutive group of 32."""
import copy,torch,triton,triton.language as tl
from speed_direct_kernels import byte_headers,byte_issue
from speed_direct import to_active
from factor_checkpoint import N,factorize
from abl2026_timer import direct
@triton.jit
def tile_headers(S,A,IDS,ROOT,TMP,STR:tl.constexpr):
    g=tl.program_id(1)
    byte_headers(S,A,IDS+g*32,ROOT,TMP+g*2*786432,STR,32)
@triton.jit
def tile_issue(S,A,IDS,ROOT,F,C,STR:tl.constexpr):
    g=tl.program_id(1)
    byte_issue(S,A,IDS+g*32,ROOT,F+g*49152,C+g*32*196608,STR,32,2)
@triton.jit
def tile_restore(F,C,ROOT,OWN,IX,Q,A):
    g=tl.load(OWN+tl.program_id(1))//32
    to_active(F+g*49152,C,ROOT,OWN,IX,Q,A,2)
class Tiles:
    def __init__(self,b,live,backing):
        self.b=b;self.live=live;self.groups=b//32;first=b*196608
        self.bytes=first+self.groups*98304
        self.raw=backing.reshape(-1)[:48*self.bytes].view(48,self.bytes)
        self.codes=self.raw[:,:first];self.factors=self.raw[:,first:].view(torch.float16)
        self.scratch=torch.empty(self.groups*2*N,device='cuda',dtype=torch.float32)
    def encode(self,l,s,idx,root):
        q=self.live.q[l];a=self.live.scale[l];g=self.groups
        tile_headers[(N//64,g)](q,a,idx,root,self.scratch,q.stride(0),num_warps=4)
        factorize[(96*g,)](self.scratch,self.factors[l],2,True,num_warps=8)
        tile_issue[(N//64,g)](q,a,idx,root,self.factors[l],self.codes[l],q.stride(0),num_warps=4)
    def restore(self,l,s,owner,idx,root):
        tile_restore[(N//512,len(owner))](self.factors[l],self.codes[l],root,owner,idx,self.live.q[l],self.live.scale[l],num_warps=4)
def transport(cross,b,live,raw,host):
    t=copy.copy(cross);t.big=Tiles(b,live,raw);t.host=host[:t.big.raw.numel()].view_as(t.big.raw)
    return t
def restore_one(tr,ls,side,row,slot):
    main=torch.cuda.current_stream()
    with torch.cuda.stream(tr.side_stream):
        side.raw[:1].copy_(side.host[slot:slot+1],non_blocking=True);side.move(True,row,True)
    with torch.cuda.stream(tr.copy):
        direct(tr.small.raw,tr.host,slot*196608,0,196608)
        direct(tr.small.raw,tr.host,tr.b*196608+slot//32*98304,196608,98304)
    main.wait_stream(tr.copy)
    for l,v in enumerate(ls):tr.small.restore(l,v['state'],tr.owners[:1],v['saved'][slot:slot+1],v['root'])
    main.wait_stream(tr.side_stream)
