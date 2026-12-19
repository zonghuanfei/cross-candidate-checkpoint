"""Decode baseline using the authors' unchanged PACE SlotLayout.step and packed state."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'sq_source'/'src'))
from statequant.kernels.slots import SlotLayout
from statequant.quantizer import Quantizer
from live_fork import Fork,reorder
import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def init_packed(S,IDS,TIME,C,SC,GC,NP,STR:tl.constexpr,CS:tl.constexpr,SS:tl.constexpr,GS:tl.constexpr,NS:tl.constexpr,G:tl.constexpr,V:tl.constexpr):
    if tl.load(TIME)==0:
        b=tl.program_id(0);h=tl.program_id(1);part=tl.program_id(2)
        block=part//(128//G);group=part%(128//G);dv=block*V+tl.arange(0,V);k=group*G+tl.arange(0,G)
        src=tl.maximum(tl.load(IDS+b),0).to(tl.int64);dest=(b+1).to(tl.int64)
        x=tl.load(S+src*STR+(h*128+dv[:,None])*128+k[None,:]).to(tl.float32)
        sc=tl.maximum((tl.maximum(tl.max(tl.abs(x),1),1.e-8)/7.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
        code=(libdevice.rint(x/sc[:,None]).to(tl.int32)+8).to(tl.uint8)
        lo,hi=tl.split(tl.reshape(code,(V,G//2,2)))
        j=group*(G//2)+tl.arange(0,G//2)
        tl.store(C+dest*CS+(h*128+dv[:,None])*64+j[None,:],lo|(hi<<4))
        tl.store(SC+dest*SS+(h*128+dv)*(128//G)+group,sc)
        if part==0:
            tl.store(GC+dest*GS+h,0.);tl.store(NP+dest*NS+h,0)
