import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
from factor_checkpoint import factorize,low_headers,N
@triton.jit
def read_byte(S,A,slot,z,STR:tl.constexpr):
    code=tl.load(S+slot[:,None]*STR+z[None,:]).to(tl.float32)
    scale=tl.load(A+slot[:,None]*6144+z[None,:]//128)
    return (code*scale).to(tl.float16).to(tl.float32)
@triton.jit
def byte_headers(S,A,IDS,PARENT,TMP,STR:tl.constexpr,B:tl.constexpr):
    g=tl.program_id(0);z=g*64+tl.arange(0,64);b=tl.arange(0,B)
    slot=tl.maximum(tl.load(IDS+b),0).to(tl.int64)
    p=tl.load(PARENT+z).to(tl.float32)
    x=read_byte(S,A,slot,z,STR)-p[None,:]
    lo=tl.min(x,0);hi=tl.max(x,0)
    tl.store(TMP+z,(hi+lo)*.5);tl.store(TMP+786432+z,(hi-lo)/3.)
@triton.jit
def byte_issue(S,A,IDS,PARENT,F,C,STR:tl.constexpr,B:tl.constexpr,R:tl.constexpr):
    row=tl.program_id(0);z=row*64+tl.arange(0,64);b=tl.arange(0,B);ids=tl.maximum(tl.load(IDS+b),0).to(tl.int64)
    x=read_byte(S,A,ids,z,STR)
    m,g=low_headers(F,z,R);p=tl.load(PARENT+z).to(tl.float32)
    q=tl.minimum(3.,tl.maximum(0.,libdevice.rint((x-p[None,:]-m[None,:])/g[None,:]+1.5))).to(tl.int32)
    a,c=tl.split(tl.reshape(q,(B,32,2)));ac=a|(c<<2);a,c=tl.split(tl.reshape(ac,(B,16,2)))
    tl.store(C+b[:,None]*196608+row*16+tl.arange(0,16)[None,:],(a|(c<<4)).to(tl.uint8))
@triton.jit
def byte_refine(S,A,IDS,P,F,C,STR:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);z=row*64+tl.arange(0,64);b=tl.arange(0,B)
    slot=tl.load(IDS+b).to(tl.int64);x=read_byte(S,A,slot,z,STR)
    m,g=low_headers(F,z,2);p=tl.load(P+z).to(tl.float32)
    h=row//256
    levels=tl.where(h%2==1,7.,3.);step=g*(3./levels)
    q=tl.clamp(libdevice.rint((x-p[None,:]-m[None,:])/step[None,:]+levels*.5),0.,levels).to(tl.int32)
    base=C+b[:,None]*245760
    a,c=tl.split(tl.reshape(q&3,(B,32,2)));ac=a|(c<<2)
    a,c=tl.split(tl.reshape(ac,(B,16,2)))
    tl.store(base+row*16+tl.arange(0,16)[None,:],(a|(c<<4)).to(tl.uint8))
    if h%2==1:
        high=(q>>2)<<(tl.arange(0,64)[None,:]%8)
        packed=tl.sum(tl.reshape(high,(B,8,8)),2)
        tl.store(base+196608+(h//2)*2048+(row%256)*8+tl.arange(0,8)[None,:],packed.to(tl.uint8))
@triton.jit
def byte_four(S,A,IDX,ROOT,C,H,STR:tl.constexpr,BITS:tl.constexpr,DIFF:tl.constexpr,SYM:tl.constexpr,V:tl.constexpr):
    tile=tl.program_id(0);b=tl.program_id(1);r=tile*V+tl.arange(0,V);d=r[:,None]*64+tl.arange(0,64)[None,:];index=tl.maximum(tl.load(IDX+b),0).to(tl.int64)
    x=(tl.load(S+index*STR+d).to(tl.float32)*tl.load(A+index*6144+d//128)).to(tl.float16).to(tl.float32)
    if DIFF:x-=tl.load(ROOT+d).to(tl.float32)
    xmin=tl.min(x,1);lo=xmin.to(tl.float16).to(tl.float32);scale=tl.maximum(((tl.max(x,1)-xmin)/((1<<BITS)-1)).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    z=tl.minimum((1<<BITS)-1,tl.maximum(0.,libdevice.rint((x-lo[:,None])/scale[:,None]))).to(tl.int32)
    if SYM:
        scale=tl.maximum((tl.max(tl.abs(x),1)/((1<<(BITS-1))-1)).to(tl.float16).to(tl.float32),5.960464477539063e-8)
        z=(tl.minimum((1<<(BITS-1))-1,tl.maximum(-((1<<(BITS-1))-1),libdevice.rint(x/scale[:,None])))+(1<<(BITS-1))).to(tl.int32)
        tl.store(H+b*12288+r,scale)
    else:
        tl.store(H+(b*12288+r)*2,lo);tl.store(H+(b*12288+r)*2+1,scale)
    if BITS==4:
        a,e=tl.split(tl.reshape(z,(V,32,2)));j=r[:,None]*32+tl.arange(0,32)[None,:];tl.store(C+b*393216+j,(a|(e<<4)).to(tl.uint8))
    elif BITS==2:
        a,e=tl.split(tl.reshape(z,(V,32,2)));ae=a|(e<<2);a,e=tl.split(tl.reshape(ae,(V,16,2)))
        j=r[:,None]*16+tl.arange(0,16)[None,:];tl.store(C+b*196608+j,(a|(e<<4)).to(tl.uint8))
    else:
        for bit in tl.static_range(BITS):
            w=tl.reshape((z>>bit)&1,(V,8,8))*(1<<tl.arange(0,8))[None,None,:]
            val=tl.sum(w,2);j=r[:,None]*(8*BITS)+bit*8+tl.arange(0,8)[None,:]
            tl.store(C+b*(98304*BITS)+j,val.to(tl.uint8))
