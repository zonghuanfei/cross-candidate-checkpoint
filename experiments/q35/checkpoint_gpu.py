"""Packed branch-axis state snapshots. CUDA kernels address serving slots directly and support restoring a subset."""
import torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
N=32*128*128
@triton.jit
def pack_columns(S,IDX,C,M,A,MAG,STR:tl.constexpr,B:tl.constexpr,BITS:tl.constexpr,FIT:tl.constexpr,Q8:tl.constexpr,CLOCK=None,PERIOD:tl.constexpr=0):
    if PERIOD:
        if tl.load(CLOCK)%PERIOD!=PERIOD-1:return
    tile=tl.program_id(0);d=tile*64+tl.arange(0,64);b=tl.arange(0,B);idx=tl.maximum(tl.load(IDX+b),0).to(tl.int64)
    x=tl.load(S+idx[:,None]*STR+d[None,:]).to(tl.float32)
    lo=tl.min(x,0);hi=tl.max(x,0);D:tl.constexpr=(1<<BITS)-1
    if FIT:
        # Remove one extreme at each end; if an extreme is tied, the second order statistic equals it.
        nlo=tl.sum((x==lo[None,:]).to(tl.int32),0);nhi=tl.sum((x==hi[None,:]).to(tl.int32),0)
        l2=tl.min(tl.where(x>lo[None,:],x,float("inf")),0)
        h2=tl.max(tl.where(x<hi[None,:],x,-float("inf")),0)
        lo=tl.where(nlo==1,l2,lo);hi=tl.where(nhi==1,h2,hi)
    mid=(lo+hi)*.5;step=tl.maximum((hi-lo)/D,1.e-11)
    if FIT:
        avg=tl.sum(x,0)/B
        for _ in tl.static_range(3):
            y=tl.maximum(0.,tl.minimum(D,libdevice.rint((x-mid[None,:])/step[None,:]+D*.5)))-D*.5
            mean=tl.sum(y,0)/B;z=y-mean[None,:]
            step=tl.maximum(tl.sum(z*(x-avg[None,:]),0)/tl.maximum(tl.sum(z*z,0),1.e-15),1.e-11)
            mid=avg-step*mean
    if Q8:
        ms=tl.maximum((tl.max(tl.abs(mid),0)/127.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
        ds=tl.maximum((tl.max(tl.abs(step),0)/127.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
        mc=tl.minimum(127.,tl.maximum(-127.,libdevice.rint(mid/ms))).to(tl.int8);dc=tl.minimum(127.,tl.maximum(0.,libdevice.rint(step/ds))).to(tl.int8)
        tl.store(M+d,mc);tl.store(A+d,dc);tl.store(MAG+tile*2,ms);tl.store(MAG+tile*2+1,ds)
        mid=mc.to(tl.float32)*ms;step=tl.maximum(dc.to(tl.float32)*ds,5.960464477539063e-8)
    else:
        mid=mid.to(tl.float16).to(tl.float32);step=tl.maximum(step.to(tl.float16).to(tl.float32),5.960464477539063e-8)
        tl.store(M+d,mid);tl.store(A+d,step)
    c=tl.maximum(0.,tl.minimum(D,libdevice.rint((x-mid[None,:])/step[None,:]+D*.5))).to(tl.int32)
    if BITS==2:
        a,e=tl.split(tl.reshape(c,(B,32,2)));ae=a|(e<<2)
        a,e=tl.split(tl.reshape(ae,(B,16,2)))
        j=tile*16+tl.arange(0,16);tl.store(C+b[:,None]*196608+j[None,:],(a|(e<<4)).to(tl.uint8))
    else:
        # Bit-plane representation, 3 planes x 8 bytes per tile. Each branch can be resumed separately.
        for bit in tl.static_range(BITS):
            w=tl.reshape((c>>bit)&1,(B,8,8))*(1<<tl.arange(0,8))[None,None,:]
            val=tl.sum(w,2);j=tile*(8*BITS)+bit*8+tl.arange(0,8)
            tl.store(C+b[:,None]*(98304*BITS)+j[None,:],val.to(tl.uint8))
@triton.jit
def unpack_columns(C,M,A,MAG,OWN,IDX,S,STR:tl.constexpr,BITS:tl.constexpr,Q8:tl.constexpr,K:tl.constexpr):
    tile=tl.program_id(0);w=tl.program_id(1);d=tile*K+tl.arange(0,K);o=tl.load(OWN+w);idx=tl.load(IDX+w).to(tl.int64)
    if BITS==2:c=(tl.load(C+o*196608+d//4).to(tl.int32)>>((d%4)*2))&3
    else:
        c=tl.full((K,),0,tl.int32)
        for bit in tl.static_range(BITS):
            code=tl.load(C+o*(98304*BITS)+(d//64)*(8*BITS)+bit*8+(d%64)//8).to(tl.int32)
            c|=((code>>(d%8))&1)<<bit
    m=tl.load(M+d).to(tl.float32);s=tl.load(A+d).to(tl.float32)
    if Q8:
        m*=tl.load(MAG+d//64*2).to(tl.float32);s*=tl.load(MAG+d//64*2+1).to(tl.float32)
    s=tl.maximum(s,5.960464477539063e-8)
    tl.store(S+idx*STR+d,m+(c.to(tl.float32)-((1<<BITS)-1)*.5)*s,mask=idx>0)
@triton.jit
def pack_alone(S,IDX,ROOT,C,H,STR:tl.constexpr,BITS:tl.constexpr,DIFF:tl.constexpr,SYM:tl.constexpr,V:tl.constexpr):
    tile=tl.program_id(0);b=tl.program_id(1);r=tile*V+tl.arange(0,V);d=r[:,None]*64+tl.arange(0,64)[None,:];index=tl.maximum(tl.load(IDX+b),0).to(tl.int64)
    x=tl.load(S+index*STR+d).to(tl.float32)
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
@triton.jit
def unpack_alone(C,H,ROOT,OWN,IDX,S,STR:tl.constexpr,BITS:tl.constexpr,DIFF:tl.constexpr,SYM:tl.constexpr,K:tl.constexpr):
    tile=tl.program_id(0);w=tl.program_id(1);d=tile*K+tl.arange(0,K);b=tl.load(OWN+w);idx=tl.load(IDX+w).to(tl.int64);P:tl.constexpr=8//BITS
    if BITS==3:
        c=tl.full((K,),0,tl.int32)
        for bit in tl.static_range(BITS):
            by=tl.load(C+b*(98304*BITS)+(d//64)*(8*BITS)+bit*8+(d%64)//8).to(tl.int32)
            c|=((by>>(d%8))&1)<<bit
    else:c=(tl.load(C+b*(786432//P)+d//P).to(tl.int32)>>((d%P)*BITS))&((1<<BITS)-1)
    if SYM:
        sc=tl.load(H+b*12288+d//64).to(tl.float32);lo=-sc*(1<<(BITS-1))
    else:
        lo=tl.load(H+(b*12288+d//64)*2).to(tl.float32);sc=tl.load(H+(b*12288+d//64)*2+1).to(tl.float32)
    y=lo+c.to(tl.float32)*sc
    if DIFF:y+=tl.load(ROOT+d)
    tl.store(S+idx*STR+d,y,mask=idx>0)
class Checkpoint:
    def __init__(self,b,tag,L=1):
        self.b=b;self.tag=tag;self.bits=int(tag[-1]);self.join=tag.startswith(('axis','fit'));self.q8='hdr8' in tag;self.fit=tag.startswith('fit');self.anchor=tag.startswith('anchor');self.sym=tag.startswith('sym')
        if self.join:fields=[(b*N*self.bits//8,torch.uint8),(N,torch.int8 if self.q8 else torch.float16),(N,torch.int8 if self.q8 else torch.float16)]+([(N//64*2,torch.float16)] if self.q8 else [])
        else:fields=[(b*N*self.bits//8,torch.uint8),(b*N//64*(1 if self.sym else 2),torch.float16)]
        self.bytes=sum(n*torch.empty((),dtype=d).element_size() for n,d in fields)
        self.raw=torch.empty((L,self.bytes),device='cuda',dtype=torch.uint8);self.fields=[];off=0
        for n,dt in fields:
            nbytes=n*torch.empty((),dtype=dt).element_size();self.fields.append(self.raw[:,off:off+nbytes].view(dt));off+=nbytes
    def encode(self,l,state,idx,root):
        f=[x[l] for x in self.fields]
        if self.join:
            code,mid,amp=f[:3];mag=f[-1]
            pack_columns[(N//64,)](state,idx,code,mid,amp,mag,state.stride(0),self.b,self.bits,self.fit,self.q8,num_warps=4)
        else:pack_alone[(N//64//8,self.b)](state,idx,root,f[0],f[1],state.stride(0),self.bits,self.anchor,self.sym,8,num_warps=4)
    def restore(self,l,state,owners,idx,root):
        f=[x[l] for x in self.fields]
        if self.join:unpack_columns[(N//512,len(owners))](f[0],f[1],f[2],f[-1],owners,idx,state,state.stride(0),self.bits,self.q8,512,num_warps=4)
        else:unpack_alone[(N//512,len(owners))](f[0],f[1],root,owners,idx,state,state.stride(0),self.bits,self.anchor,self.sym,512,num_warps=4)
