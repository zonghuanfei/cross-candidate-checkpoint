import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def store_root4(ROOT,Q,G,FIRST,H:tl.constexpr):
    row=tl.program_id(0);h=tl.program_id(1);l=FIRST+tl.program_id(2)
    z=row*128+tl.arange(0,128)
    p=tl.load(ROOT+l).to(tl.pointer_type(tl.bfloat16))
    v=tl.reshape(tl.load(p+h*16384+z).to(tl.float32),(2,64))
    s=tl.maximum((tl.maximum(tl.max(tl.abs(v),1),1e-8)/7).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    code=tl.clamp(libdevice.rint(v/s[:,None])+8,1,15).to(tl.int32)
    x,y=tl.split(tl.reshape(code,(64,2)))
    tl.store(Q+((l*H+h)*128+row)*64+tl.arange(0,64),(x|(y<<4)).to(tl.uint8))
    tl.store(G+((l*H+h)*128+row)*2+tl.arange(0,2),s)
