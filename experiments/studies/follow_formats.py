"""Physical codecs for the folded PACE base. Raw buffers include encoded scales."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from zdev import transform


@triton.jit
def read4(A,l,b,z,NL:tl.constexpr,SLOT:tl.constexpr,S:tl.constexpr,SC:tl.constexpr):
    p=A+((b+1)*NL+l)*SLOT
    q=(tl.load(p+S+z//2).to(tl.int32)>>(4*(z%2)))&15
    g=tl.load((p+SC).to(tl.pointer_type(tl.float16))+z//64).to(tl.float32)
    return (q-8).to(tl.float32)*g

@triton.jit
def write4(A,l,b,h,t,y,NL:tl.constexpr,SLOT:tl.constexpr,S:tl.constexpr,SC:tl.constexpr):
    p=A+((b+1)*NL+l)*SLOT
    u=tl.reshape(y,(8,64))
    scale=tl.maximum((tl.maximum(tl.max(tl.abs(u),1),1.e-8)/7).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    q=tl.clamp(libdevice.rint(u/scale[:,None])+8,1,15).to(tl.int32)
    lo,hi=tl.split(tl.reshape(q,(256,2)))
    tl.store(p+S+h*8192+t*256+tl.arange(0,256),(lo|(hi<<4)).to(tl.uint8))
    tl.store((p+SC).to(tl.pointer_type(tl.float16))+h*256+t*8+tl.arange(0,8),scale)

@triton.jit
def make_anchor(ROOT,Q,G,FIRST,NL:tl.constexpr,H:tl.constexpr):
    row=tl.program_id(0);h=tl.program_id(1);l=FIRST+tl.program_id(2)
    ix=(h*128+row)*128+tl.arange(0,128)
    rp=tl.load(ROOT+l).to(tl.pointer_type(tl.bfloat16))
    x=tl.load(rp+ix).to(tl.float32)
    scale=tl.maximum((tl.max(tl.abs(x),0)/127.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    tl.store(G+(l*H+h)*128+row,scale)
    tl.store(Q+l*H*16384+ix,libdevice.rint(x/scale).to(tl.int8))

@triton.jit
def center(ROOT,Q,G,l,h,z,H:tl.constexpr,Q8:tl.constexpr):
    if Q8==4:
        idx=(l*H+h)*16384+z
        code=(tl.load(Q+idx//2).to(tl.int32)>>(4*(idx%2)))&15
        return (code-8).to(tl.float32)*tl.load(G+idx//64).to(tl.float32)
    elif Q8:
        return tl.load(Q+(l*H+h)*16384+z).to(tl.float32)*tl.load(G+(l*H+h)*128+z//128).to(tl.float32)
    else:
        rp=tl.load(ROOT+l).to(tl.pointer_type(tl.bfloat16))
        return tl.load(rp+h*16384+z).to(tl.float32)

@triton.jit
def headers(A,ROOT,Q,G,TMP,BITS,FIRST,NL:tl.constexpr,H:tl.constexpr,SLOT:tl.constexpr,S:tl.constexpr,SC:tl.constexpr,
            Q8:tl.constexpr,TRIM:tl.constexpr):
    z=tl.program_id(0)*64+tl.arange(0,64);h=tl.program_id(1);i=tl.program_id(2);l=FIRST+i
    if tl.load(BITS+l*H+h)==0:return
    b=tl.arange(0,32).to(tl.int64)
    y=read4(A,l,b[:,None],h*16384+z[None,:],NL,SLOT,S,SC)-center(ROOT,Q,G,l,h,z,H,Q8)[None,:]
    lo=tl.min(y,0);hi=tl.max(y,0)
    if TRIM:
        nlo=tl.sum((lo[None,:]==y).to(tl.int32),0);nhi=tl.sum((hi[None,:]==y).to(tl.int32),0)
        lo=tl.where(nlo>1,lo,tl.min(tl.where(y>lo[None,:],y,float('inf')),0))
        hi=tl.where(nhi>1,hi,tl.max(tl.where(y<hi[None,:],y,-float('inf')),0))
    addr=TMP+((i*H+h)*2)*16384+z
    tl.store(addr,(hi+lo)*.5);tl.store(addr+16384,(hi-lo)/3.)

@triton.jit
def factor(TMP,RAW,OFF,BITS,FIRST,H:tl.constexpr):
    idx=tl.program_id(0);i=tl.program_id(1);h=idx//2;field=idx%2;l=FIRST+i
    if tl.load(BITS+l*H+h)==0:return
    p=(RAW+tl.load(OFF+l*H+h)).to(tl.pointer_type(tl.float16))+field*512
    v=tl.arange(0,128);k=tl.arange(0,128)
    x=tl.load(TMP+((i*H+h)*2+field)*16384+v[:,None]*128+k[None,:])
    for j in tl.static_range(2):
        ix=tl.argmax(tl.sum(x*x,1),0);rr=tl.sum(tl.where(v[:,None]==ix,x,0.),0)
        uu=tl.sum(x*rr[None,:],1);rr=tl.sum(uu[:,None]*x,0)
        rr=rr/tl.maximum(tl.sqrt(tl.sum(rr*rr,0)),1.e-14)
        uu=tl.sum(x*rr[None,:],1)
        tl.store(p+j*256+v,uu);tl.store(p+j*256+128+k,rr);x-=uu[:,None]*rr[None,:]

@triton.jit
def headparams(ptr,z):
    v=z//128;k=z%128
    fp=ptr.to(tl.pointer_type(tl.float16))
    m=tl.full(z.shape,0,tl.float32);w=tl.full(z.shape,0,tl.float32)
    for i in tl.static_range(2):
        m=tl.fma(tl.load(fp+i*256+v).to(tl.float32),tl.load(fp+i*256+128+k).to(tl.float32),m)
        w=tl.fma(tl.load(fp+512+i*256+v).to(tl.float32),tl.load(fp+512+i*256+128+k).to(tl.float32),w)
    return m,tl.maximum(w,5.960464477539063e-8)

@triton.jit
def encode(A,ROOT,Q,G,RAW,OFF,BITS,FIRST,NL:tl.constexpr,H:tl.constexpr,SLOT:tl.constexpr,S:tl.constexpr,SC:tl.constexpr,Q8:tl.constexpr):
    t=tl.program_id(0);h=tl.program_id(1);l=FIRST+tl.program_id(2);bits=tl.load(BITS+l*H+h)
    if bits==0:return
    z=t*64+tl.arange(0,64);b=tl.arange(0,32).to(tl.int64)
    ptr=RAW+tl.load(OFF+l*H+h)
    mid,g=headparams(ptr,z);lev=(1<<bits)-1
    y=read4(A,l,b[:,None],h*16384+z[None,:],NL,SLOT,S,SC)
    base=center(ROOT,Q,G,l,h,z,H,Q8)
    code=tl.clamp(libdevice.rint(((y-base[None,:])-mid[None,:])/(g*(3./lev))[None,:]+lev*.5),0,lev).to(tl.int32)
    dst=ptr+2048+b[:,None]*bits*2048
    if bits>=2:
        aa,bb=tl.split(tl.reshape(code&3,(32,32,2)))
        cc,dd=tl.split(tl.reshape(aa|(bb<<2),(32,16,2)))
        tl.store(dst+t*16+tl.arange(0,16)[None,:],(cc|(dd<<4)).to(tl.uint8))
    if bits!=2:
        extra=tl.where(bits==3,4096,0);vbit=(code>>(bits-1))&1
        byte=tl.sum(tl.reshape(vbit<<(tl.arange(0,64)[None,:]%8),(32,8,8)),2)
        tl.store(dst+extra+t*8+tl.arange(0,8)[None,:],byte.to(tl.uint8))

@triton.jit
def restore(A,ROOT,Q,G,RAW,OFF,BITS,FIRST,NL:tl.constexpr,H:tl.constexpr,SLOT:tl.constexpr,S:tl.constexpr,SC:tl.constexpr,Q8:tl.constexpr):
    t=tl.program_id(0);b=tl.program_id(1).to(tl.int64);idx=tl.program_id(2);h=idx%H;l=FIRST+idx//H
    bits=tl.load(BITS+l*H+h);z=t*512+tl.arange(0,512)
    if bits>0:
        ptr=RAW+tl.load(OFF+l*H+h);m,g=headparams(ptr,z);dst=ptr+2048+b*bits*2048
        if bits>=2:code=(tl.load(dst+z//4).to(tl.int32)>>(2*(z%4)))&3
        else:code=tl.full((512,),0,tl.int32)
        if bits!=2:
            extra=tl.where(bits==3,4096,0);hi=(tl.load(dst+extra+z//8).to(tl.int32)>>(z%8))&1
            code|=hi<<(bits-1)
        lev=(1<<bits)-1
        y=center(ROOT,Q,G,l,h,z,H,Q8)+m+(code.to(tl.float32)-lev*.5)*(g*(3./lev))
    else:y=tl.full((512,),0.,tl.float32)
    write4(A,l,b,h,t,y,NL,SLOT,S,SC)

@triton.jit
def drop_tail(A,DROP,NL:tl.constexpr,H:tl.constexpr,SLOT:tl.constexpr,UB:tl.constexpr):
    lh=tl.load(DROP+tl.program_id(0));b=tl.program_id(1).to(tl.int64)
    dst=A+((b+1)*NL+lh//H)*SLOT+UB+(lh%H)*8*128
    tl.store(dst+tl.arange(0,128),0)

@triton.jit
def ds_pack(A,RAW,FIRST,NL:tl.constexpr,H:tl.constexpr,SLOT:tl.constexpr,S:tl.constexpr,SC:tl.constexpr,BITS:tl.constexpr):
    h=tl.program_id(0);b=tl.program_id(1).to(tl.int64);l=FIRST+tl.program_id(2)
    v=tl.arange(0,128);k=tl.arange(0,128);z=v[:,None]*128+k[None,:]
    x=read4(A,l,b,h*16384+z,NL,SLOT,S,SC)
    ch=tl.maximum(tl.sqrt(tl.sum(tl.abs(x),1)/128).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    key=tl.maximum(tl.max(tl.abs(x)/ch[:,None],0).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    limit=(1<<(BITS-1))-1
    q=(tl.clamp(libdevice.rint(x/tl.maximum(ch[:,None]*key[None,:],1.e-12)*limit),-limit,limit).to(tl.int32)+limit)
    dst=RAW+((l*32+b)*H+h)*(BITS*2048+512)
    param=dst.to(tl.pointer_type(tl.float16));tl.store(param+v,ch);tl.store(param+128+k,key)
    if BITS==4:
        lo,hi=tl.split(tl.reshape(q,(8192,2)));tl.store(dst+512+tl.arange(0,8192),(lo|(hi<<4)).to(tl.uint8))
    else:
        a,c=tl.split(tl.reshape(q,(8192,2)));a,c=tl.split(tl.reshape(a|(c<<2),(4096,2)))
        tl.store(dst+512+tl.arange(0,4096),(a|(c<<4)).to(tl.uint8))

@triton.jit
def ds_restore(A,RAW,FIRST,NL:tl.constexpr,H:tl.constexpr,SLOT:tl.constexpr,S:tl.constexpr,SC:tl.constexpr,BITS:tl.constexpr):
    t=tl.program_id(0);b=tl.program_id(1).to(tl.int64);lh=tl.program_id(2);l=FIRST+lh//H;h=lh%H
    z=t*512+tl.arange(0,512);dst=RAW+((l*32+b)*H+h)*(BITS*2048+512)
    n=8//BITS;q=((tl.load(dst+512+z//n).to(tl.int32)>>((z%n)*BITS))&((1<<BITS)-1))-((1<<(BITS-1))-1)
    scale=dst.to(tl.pointer_type(tl.float16))
    y=q.to(tl.float32)*tl.load(scale+z//128).to(tl.float32)*tl.load(scale+128+z%128).to(tl.float32)/((1<<(BITS-1))-1)
    write4(A,l,b,h,t,y,NL,SLOT,S,SC)

@triton.jit
def z_convert(A,DENSE,ROOT,FIRST,NL:tl.constexpr,H:tl.constexpr,SLOT:tl.constexpr,S:tl.constexpr,SC:tl.constexpr,RES:tl.constexpr,IN:tl.constexpr):
    t=tl.program_id(0);b=tl.program_id(1).to(tl.int64);i=tl.program_id(2);h=i%H;l=FIRST+i//H
    z=t*512+tl.arange(0,512)
    p=DENSE+(i*32+b)*16384+z
    if RES:
        ptr=tl.load(ROOT+l).to(tl.pointer_type(tl.bfloat16))
        root=tl.load(ptr+h*16384+z).to(tl.float32)
    else:root=tl.full((512,),0,tl.float32)
    if IN:write4(A,l,b,h,t,tl.load(p)+root,NL,SLOT,S,SC)
    else:tl.store(p,read4(A,l,b,h*16384+z,NL,SLOT,S,SC)-root)
