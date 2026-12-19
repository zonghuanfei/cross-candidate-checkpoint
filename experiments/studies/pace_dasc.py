"""DASC NR mask over a native PACE-4 archive, for the workload with one pending token."""
import math
import re
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open


def weight_horizons(hv, layers):
    model=Path('/model')
    wm=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    def layer(name):return int(re.search(r'layers\.(\d+)',name)[1])
    keys=sorted((k for k in wm if k.endswith('linear_attn.A_log') and 'mtp' not in k),key=layer)
    def read(k):
        with safe_open(model/wm[k],framework='pt',device='cpu') as f:return f.get_tensor(k).double()
    values=torch.stack([-math.log(.001)/(read(k).exp()*torch.nn.functional.softplus(read(k.replace('A_log','dt_bias'))-.3)) for k in keys])
    assert values.shape==(layers,hv) and torch.isfinite(values).all() and torch.all(values>0)
    return values, [layer(k) for k in keys]


@triton.jit
def move_value(A,W,SELECT,REVERSE,FIRST,NL:tl.constexpr,H:tl.constexpr,N:tl.constexpr,
               SLOT:tl.constexpr, PITCH:tl.constexpr, S:tl.constexpr, SC:tl.constexpr,
               UB:tl.constexpr, UBS:tl.constexpr, GC:tl.constexpr, GB:tl.constexpr, NP:tl.constexpr,
               LOAD:tl.constexpr,TILE:tl.constexpr):
    tile=tl.program_id(0)
    idx=tl.program_id(1)
    b=(FIRST+tl.program_id(2)).to(tl.int64)
    if LOAD:
        lh=idx
        rank=tl.load(REVERSE+idx)
    else:
        rank=idx
        lh=tl.load(SELECT+idx)
    h=lh%H
    layer=lh//H
    a=A+((b+1)*NL+layer)*SLOT
    w=W+b*PITCH
    if tile<8192//TILE+1:
        if tile<8192//TILE:
            core_i=tl.arange(0,TILE)
            core_av=a+S+h*8192+tile*TILE+core_i
            if LOAD:
                core_x=tl.load(w+tl.maximum(rank,0)*8704+tile*TILE+core_i,mask=rank>=0,other=136)
                tl.store(core_av,core_x)
            else:tl.store(w+rank*8704+tile*TILE+core_i,tl.load(core_av))
        else:
            scale_i=tl.arange(0,512)
            scale_av=a+SC+h*512+scale_i
            if LOAD:
                scale_x=tl.load(w+tl.maximum(rank,0)*8704+8192+scale_i,mask=rank>=0,other=0)
                tl.store(scale_av,scale_x)
            else:tl.store(w+rank*8704+8192+scale_i,tl.load(scale_av))
    else:
        # UB[hv,m,128], UBS[hv,m], GB[hv,m], GCUR[hv]; persist live entry 0.
        i=tl.arange(0,256)
        vptr=tl.where(i<128,UB+h*8*128+i,
             tl.where(i<130,UBS+h*8*2+i-128,
             tl.where(i<134,GC+h*4+i-130,GB+h*8*4+i-134)))
        live=i<138
        offs=N*8704+tl.maximum(rank,0)*140+i
        if LOAD:
            x=tl.load(w+offs,mask=live & (rank>=0),other=0)
            tl.store(a+vptr,x,mask=live)
            tl.store((a+NP).to(tl.pointer_type(tl.int32))+h,1)
        else:tl.store(w+offs,tl.load(a+vptr,mask=live,other=0),mask=live)


@triton.jit
def move_key(A,W,FIRST,NL:tl.constexpr,HK:tl.constexpr,N:tl.constexpr,
             SLOT:tl.constexpr,PITCH:tl.constexpr,KB:tl.constexpr,KBS:tl.constexpr,LOAD:tl.constexpr):
    lh=tl.program_id(0);b=(FIRST+tl.program_id(1)).to(tl.int64)
    h=lh%HK;l=lh//HK
    z=tl.arange(0,256)
    a=A+((b+1)*NL+l)*SLOT+tl.where(z<128,KB+h*8*128+z,KBS+h*8*2+z-128)
    w=W+b*PITCH+N*8844+lh*132+z
    if LOAD:tl.store(a,tl.load(w,mask=z<130,other=0),mask=z<130)
    else:tl.store(w,tl.load(a,mask=z<130,other=0),mask=z<130)


class HeadArchive:
    def __init__(self,arc,budget,horizons):
        self.p=arc.ctl.pace
        b1,self.nl,self.slot=self.p.big.shape
        self.b=b1-1
        layout=self.p.layout
        self.h,self.hk=layout.HV,layout.HK
        assert self.p.big.is_contiguous() and layout.m==8 and layout.DK==layout.DV==128
        self.n=min(self.nl*self.h,(budget//self.b-self.nl*self.hk*132)//8844)
        ordered=horizons.flatten().argsort(descending=True,stable=True)
        ids=ordered[:self.n].sort().values.int()
        rank=torch.full((self.nl*self.h,),-1,dtype=torch.int32)
        rank[ids.long()]=torch.arange(self.n,dtype=torch.int32)
        self.mask=(rank>=0).view(self.nl,self.h).cuda()
        self.ids,self.rank=ids.cuda(),rank.cuda()
        self.pitch=self.n*8844+self.nl*self.hk*132
        self.raw=torch.zeros((self.b,self.pitch),device='cuda',dtype=torch.uint8)
        self.host=arc.packed.host.view(-1)[:self.raw.numel()].view_as(self.raw)
        self.copy,self.aux=arc.packed.copy,arc.packed.side_stream
        self.core=[layout.fields[name][0] for name in ('S','SC','UB','UBS','GCUR','GB','NPTR')]
        self.tile,self.chunk=2048,8
        self.keys=[layout.fields[name][0] for name in ('KB','KBS')]
        self.info=dict(retained=self.n,heads=self.h*self.nl,actual=self.raw.numel(),budget=budget,
            min_kept=float(horizons.flatten()[ordered[self.n-1]]),max_dropped=float(horizons.flatten()[ordered[self.n]]),
            key_bytes=self.b*self.nl*self.hk*132,mask=ids.tolist())
        assert 0<=budget-self.raw.numel()<self.b*8844
    def move(self,first,count,inward):
        group=self.nl*self.h if inward else self.n
        move_value[(8192//self.tile+2,group,count)](self.p.big,self.raw,self.ids,self.rank,first,self.nl,self.h,self.n,
            self.slot,self.pitch,*self.core,inward,self.tile,num_warps=4)
        move_key[(self.nl*self.hk,count)](self.p.big,self.raw,first,self.nl,self.hk,self.n,
            self.slot,self.pitch,*self.keys,inward,num_warps=4)
    def save(self,side):
        assert self.p.pending_count==1
        with torch.cuda.stream(self.aux):
            side.move(False);side.host.copy_(side.raw,non_blocking=True)
        main=torch.cuda.current_stream()
        for i in range(0,self.b,self.chunk):
            self.move(i,self.chunk,False);self.copy.wait_stream(main)
            with torch.cuda.stream(self.copy):self.host[i:i+self.chunk].copy_(self.raw[i:i+self.chunk],non_blocking=True)
        return self.raw.numel()+side.raw.numel()
    def restore(self,side):
        main=torch.cuda.current_stream()
        with torch.cuda.stream(self.aux):
            side.raw.copy_(side.host,non_blocking=True);side.move(True)
        for i in range(0,self.b,self.chunk):
            with torch.cuda.stream(self.copy):self.raw[i:i+self.chunk].copy_(self.host[i:i+self.chunk],non_blocking=True)
            main.wait_stream(self.copy);self.move(i,self.chunk,True)
        main.wait_stream(self.aux)
