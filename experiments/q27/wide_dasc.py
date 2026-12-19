"""DASC-NR + column INT8 using the same live 8-bit recurrence as the competitor."""
import json,math
from pathlib import Path
import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def pack(Q,A,LAY,HEAD,OUT,B:tl.constexpr,PITCH:tl.constexpr):
    tile=tl.program_id(0);rank=tl.program_id(1);row=tl.program_id(2)
    l=tl.load(LAY+rank).to(tl.int64);h=tl.load(HEAD+rank)
    ptr=(l*(B+1)+row+1)*786432+h*16384
    v=tl.arange(0,128);k=tile*8+tl.arange(0,8)
    z=v[:,None]*128+k[None,:]
    x=tl.load(Q+ptr+z).to(tl.float32)*tl.load(A+ptr//128+v)[:,None]
    sc=tl.max(tl.abs(x),0)/127.;sc=tl.where(sc>0,sc,1.)
    raw=OUT+row*PITCH+rank*16896
    tl.store(raw.to(tl.pointer_type(tl.int8))+z,libdevice.rint(x/sc[None,:]).to(tl.int8))
    tl.store((raw+16384).to(tl.pointer_type(tl.float32))+k,sc)
@triton.jit
def unpack(Q,A,ST,IX,RANK,IN,START,B:tl.constexpr,PITCH:tl.constexpr,SSTR:tl.constexpr,SINGLE:tl.constexpr):
    tile=tl.program_id(0);lh=tl.program_id(1);row=tl.program_id(2)
    l=(lh//48).to(tl.int64);h=lh%48;rank=tl.load(RANK+lh)
    v=tile*4+tl.arange(0,4);k=tl.arange(0,128);z=v[:,None]*128+k[None,:]
    if rank>=0:
        raw=IN+row*PITCH+rank*16896
        x=tl.load(raw.to(tl.pointer_type(tl.int8))+z).to(tl.float32)*tl.load((raw+16384).to(tl.pointer_type(tl.float32))+k)[None,:]
    else:x=tl.full((4,128),0.,tl.float32)
    if SINGLE:
        st=tl.load(ST+l).to(tl.pointer_type(tl.bfloat16));ix=tl.load(IX+l).to(tl.pointer_type(tl.int32))
        slot=tl.load(ix+START).to(tl.int64)
        tl.store(st+slot*SSTR+h*16384+z,x)
    else:
        ptr=((l*(B+1)+row+1)*48+h)*16384
        sc=tl.maximum(tl.max(tl.abs(x),1)/127.,1.e-16)
        tl.store(A+ptr//128+v,sc);tl.store(Q+ptr+z,libdevice.rint(x/sc[:,None]).to(tl.int8))
class WideDasc:
    def __init__(self,b,live,common):
        self.b=b;self.live=live
        H=torch.tensor(json.loads((Path(__file__).parent/'dasc_masks.json').read_text())['horizons'],dtype=torch.float64)
        budget=b*9*2**20+int(76.5*2**20)
        n=budget//(b*16896);s=H.flatten().sort(descending=True).values
        cut=(s[n-1]+s[n])/2;mask=H>cut;ij=mask.nonzero().int();rank=torch.full_like(H,-1,dtype=torch.int32)
        rank[mask]=torch.arange(len(ij),dtype=torch.int32)
        self.lay=ij[:,0].contiguous().cuda();self.head=ij[:,1].contiguous().cuda();self.rank=rank.cuda()
        self.pitch=len(ij)*16896
        self.raw=torch.empty((b,self.pitch),device='cuda',dtype=torch.uint8)
        self.host=common[:self.raw.numel()].view_as(self.raw);self.ptrs=None
    def set_ls(self,ls):
        if self.ptrs is None:
            self.ptrs=[torch.tensor([x[k].data_ptr() for x in ls],device='cuda',dtype=torch.int64) for k in ('state','saved')]
            self.stride=ls[0]['state'].stride(0)
            assert all(x['state'].dtype==torch.bfloat16 and x['state'].stride(0)==self.stride for x in ls)
    def save(self,ls,side,io):
        self.set_ls(ls)
        with torch.cuda.stream(io.side_stream):side.move(False);side.host.copy_(side.raw,non_blocking=True)
        pack[(16,len(self.lay),self.b)](self.live.q,self.live.scale,self.lay,self.head,self.raw,self.b,self.pitch,num_warps=4)
        io.copy.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(io.copy):self.host.copy_(self.raw,non_blocking=True)
        return self.raw.numel()+side.host.numel()
    def restore(self,keep,slot,row,side,io):
        start=slot if keep==1 else 0
        with torch.cuda.stream(io.side_stream):
            side.raw[:keep].copy_(side.host[start:start+keep],non_blocking=True);side.move(True,row,keep==1)
        with torch.cuda.stream(io.copy):
            self.raw[:keep].copy_(self.host[start:start+keep],non_blocking=True)
            unpack[(32,2304,keep)](self.live.q,self.live.scale,*self.ptrs,self.rank,self.raw,start,self.b,self.pitch,self.stride,keep==1,num_warps=4)
        main=torch.cuda.current_stream();main.wait_stream(io.copy);main.wait_stream(io.side_stream)
