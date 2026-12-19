"""Independent affine two-bit checkpoints of the actual folded PACE base."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from factor_checkpoint import N

@triton.jit
def encode(S,A,P,OUT,FIRST,SS:tl.constexpr,CS:tl.constexpr,PITCH:tl.constexpr,G:tl.constexpr,ROOT:tl.constexpr,T:tl.constexpr):
    tile=tl.program_id(0);b=FIRST+tl.program_id(1);l=tl.program_id(2)
    state=tl.load(S+l).to(tl.pointer_type(tl.uint8));scale=tl.load(A+l).to(tl.pointer_type(tl.float16))
    z=tile*T+tl.arange(0,T)
    packed=(tl.load(state+(b+1)*SS+z//2).to(tl.int32)>>(4*(z%2)))&15
    x=(packed.to(tl.float32)-8.)*tl.load(scale+(b+1)*CS+z//64).to(tl.float32)
    if ROOT:
        p=tl.load(P+l).to(tl.pointer_type(tl.bfloat16))
        x-=tl.load(p+z).to(tl.float32)
    grp=tl.reshape(x,(T//G,G))
    lo=tl.min(grp,1);hi=tl.max(grp,1)
    mid=((lo+hi)*0.5).to(tl.float16).to(tl.float32)
    step=tl.maximum(((hi-lo)/3.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    dst=OUT+(b*48+l)*PITCH
    head=(dst+196608).to(tl.pointer_type(tl.float16))+(tile*(T//G)+tl.arange(0,T//G))*2
    tl.store(head,mid);tl.store(head+1,step)
    codes=tl.reshape(tl.clamp(libdevice.rint(tl.div_rn(grp-mid[:,None],step[:,None])+1.5),0.,3.).to(tl.int32),(T//4,2,2))
    a,d=tl.split(codes)
    a,d=tl.split(a|(d<<2))
    tl.store(dst+tile*T//4+tl.arange(0,T//4),(a|(d<<4)).to(tl.uint8))

@triton.jit
def decode(INP,S,A,P,FIRST,SS:tl.constexpr,CS:tl.constexpr,PITCH:tl.constexpr,G:tl.constexpr,ROOT:tl.constexpr):
    tile=tl.program_id(0);b=FIRST+tl.program_id(1);l=tl.program_id(2)
    state=tl.load(S+l).to(tl.pointer_type(tl.uint8));scale=tl.load(A+l).to(tl.pointer_type(tl.float16))
    z=tile*512+tl.arange(0,512)
    src=INP+(b*48+l)*PITCH
    codes=(tl.load(src+z//4).to(tl.int32)>>(2*(z%4)))&3
    h=(src+196608).to(tl.pointer_type(tl.float16))+(z//G)*2
    x=(codes.to(tl.float32)-1.5)*tl.load(h+1).to(tl.float32)+tl.load(h).to(tl.float32)
    if ROOT:
        p=tl.load(P+l).to(tl.pointer_type(tl.bfloat16))
        x+=tl.load(p+z).to(tl.float32)
    v=tl.reshape(x,(8,64))
    sc=tl.maximum((tl.maximum(tl.max(tl.abs(v),1),1.e-8)/7.).to(tl.float16).to(tl.float32),5.960464477539063e-8)
    q=tl.clamp(libdevice.rint(tl.div_rn(v,sc[:,None]))+8.,1.,15.).to(tl.int32)
    a,c=tl.split(tl.reshape(q,(256,2)))
    tl.store(state+(b+1)*SS+tile*256+tl.arange(0,256),(a|(c<<4)).to(tl.uint8))
    tl.store(scale+(b+1)*CS+tile*8+tl.arange(0,8),sc)

class Independent:
    def __init__(self,arc):
        self.p=arc.ctl.pace
        self.b=self.p.group
        self.native=arc.packed
        self.views={}
        self.storage=torch.empty((self.b*48*(N//4+N//64*4),),device='cuda',dtype=torch.uint8)
    def setup(self,layers):
        if self.views:return
        ptrs=lambda xs:torch.tensor([x.data_ptr() for x in xs],device='cuda',dtype=torch.int64)
        self.roots=ptrs([s['root'] for s in layers])
        for k in (1,self.b):
            v=[self.p.pool[l,k]['v'] for l in range(48)]
            self.views[k]=(ptrs([d['S'] for d in v]),ptrs([d['SC'] for d in v]),v[0]['S'].stride(0),v[0]['SC'].stride(0))
    def buffers(self,tag):
        g=1024 if tag=='rowres' else 64
        pitch=N//4+N//g*4
        size=self.b*48*pitch
        return g,pitch,self.storage[:size].view(self.b,48,pitch),self.native.host.view(-1)[:size].view(self.b,48,pitch)
    def save(self,tag,layers,side):
        self.setup(layers)
        g,pitch,dev,host=self.buffers(tag);s,a,ss,cs=self.views[self.b]
        tr=self.native;main=torch.cuda.current_stream()
        with torch.cuda.stream(tr.side_stream):
            side.move(False);side.host.copy_(side.raw,non_blocking=True)
        chunk=8
        for i in range(0,self.b,chunk):
            encode[(N//max(g,512),chunk,48)](s,a,self.roots,dev,i,ss,cs,pitch,g,tag=='rowres',max(g,512),num_warps=4,enable_fp_fusion=False)
            tr.copy.wait_stream(main)
            with torch.cuda.stream(tr.copy):host[i:i+chunk].copy_(dev[i:i+chunk],non_blocking=True)
        with torch.cuda.stream(tr.copy):self.p.transfer(tr.host,self.b,0,True,skip_core=True)
        return dev.numel()+self.p.tail_width*self.b*48+side.raw.numel()
    def restore(self,tag,keep,slot,row,side):
        g,pitch,dev,host=self.buffers(tag)
        tr=self.native;main=torch.cuda.current_stream();s,a,ss,cs=self.views[keep]
        with torch.cuda.stream(tr.side_stream):
            hh=side.host[slot:slot+1] if keep==1 else side.host
            side.raw[:keep].copy_(hh,non_blocking=True);side.move(True,row,keep==1)
        chunk=min(8,keep)
        for i in range(0,keep,chunk):
            start=slot if keep==1 else i
            with torch.cuda.stream(tr.copy):dev[i:i+chunk].copy_(host[start:start+chunk],non_blocking=True)
            main.wait_stream(tr.copy)
            decode[(N//512,chunk,48)](dev,s,a,self.roots,i,ss,cs,pitch,g,tag=='rowres',num_warps=4,enable_fp_fusion=False)
        with torch.cuda.stream(tr.copy):self.p.transfer(tr.host,keep,slot,False,skip_core=True)
        main.wait_stream(tr.copy);main.wait_stream(tr.side_stream)

    def reference(self,tag,layers,keep,slot):
        # Compute expected restored Q4 values in PyTorch for a live, full layer.
        g,pitch,dev,host=self.buffers(tag)
        v=self.p.pool[11,self.b]['v']
        b=slot if keep==1 else self.b-1
        vals=v['S'][b+1].reshape(-1).to(torch.int32)
        pairs=torch.stack([vals&15,vals>>4],dim=1).reshape(-1)
        scales=v['SC'][b+1].reshape(-1).float().repeat_interleave(64)
        root=layers[11]['root'].float().reshape(-1) if tag=='rowres' else 0.
        y=((pairs.float()-8)*scales-root).view(-1,g)
        lo=y.amin(1,keepdim=True);hi=y.amax(1,keepdim=True)
        mid=((hi+lo)*.5).half().float()
        step=((hi-lo)/3.).half().float().clamp_min(2**-24)
        q=((y-mid)/step+1.5).round().clamp(0,3)
        x=((q-1.5)*step+mid).reshape(-1)+root
        groups=x.view(-1,64)
        sc=(groups.abs().amax(1).clamp_min(1.e-8)/7.).half().float().clamp_min(2**-24)
        q=(groups/sc[:,None]).round().add(8.).clamp(1,15).to(torch.uint8).reshape(-1,2)
        return (q[:,0]|(q[:,1]<<4)),sc.half(),(0 if keep==1 else b)
    def verify(self,ref,keep):
        codes,sc,b=ref;v=self.p.pool[11,keep]['v']
        o=v['S'][b+1].reshape(-1);p=v['SC'][b+1].reshape(-1)
        # Rare FMA/tie differences may move a single quantization bin.
        assert torch.equal(sc,p),('scale mismatch',float((sc!=p).float().mean()))
        bad=(codes!=o).float().mean().item()
        if bad:
            def unpack(u):
                return torch.stack((u&15,u>>4),dim=-1).reshape(-1).to(torch.int32)
            want=unpack(codes);got=unpack(o)
            err=(want-got).abs()
            print('reference code diagnostics',bad,int(err.max()),int(err.count_nonzero()),flush=True)
        assert bad<3e-4,('code mismatch',bad)
        print("reference comparison, packed bytes differing",bad,flush=True)
