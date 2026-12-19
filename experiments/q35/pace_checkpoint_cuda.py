"""Packed conditional formats for the warm-prefill pause trial. Axis is in canonical [key,value] notation."""
import json,torch,triton,triton.language as tl
from triton.language.extra.cuda import libdevice
from pathlib import Path
from factor_checkpoint import N,FactorCheckpoint
from checkpoint_gpu import Checkpoint
R=Path(__file__).resolve().parent
@triton.jit
def had(x,z):
    for i in tl.static_range(7):
        k=1<<i;v=tl.gather(x,z^k,0);x=tl.where((z&k)==0,x+v,v-x)
    return x*.08838834764831845
@triton.jit
def small_pack(S,IX,BUF,SS:tl.constexpr,BS:tl.constexpr,G:tl.constexpr,KEY:tl.constexpr,ROT:tl.constexpr,AFF:tl.constexpr):
    row=tl.program_id(0);b=tl.program_id(1);z=tl.arange(0,128);slot=tl.load(IX+b).to(tl.int64)
    if KEY: path=row*128+z
    else:path=(row//128)*16384+z*128+(row%128)
    x=tl.load(S+slot*SS+path).to(tl.float32)
    if ROT:x=had(x,z)
    v=tl.reshape(x,(128//G,G));k=tl.arange(0,128//G)
    H=(BUF+b*BS+196608).to(tl.pointer_type(tl.float16))
    if AFF:
        lo=tl.min(v,1);hi=tl.max(v,1)
        w=tl.maximum((tl.maximum((hi-lo)/3.,1.e-12)).to(tl.float16).to(tl.float32),5.960464477539063e-8)
        a=lo.to(tl.float16).to(tl.float32)
        q=tl.clamp(libdevice.rint((v-a[:,None])/w[:,None]),0.,3.)
        tl.store(H+(row*(128//G)+k)*2,a);tl.store(H+(row*(128//G)+k)*2+1,w)
    else:
        w=tl.maximum(tl.maximum(tl.max(tl.abs(v),1),1.e-8).to(tl.float16).to(tl.float32),5.960464477539063e-8)
        q=tl.clamp(libdevice.rint(v/w[:,None]),-1.,1.)+1.
        tl.store(H+row*(128//G)+k,w)
    aa,c=tl.split(tl.reshape(q.to(tl.int32),(64,2)));ac=aa|(c<<2)
    aa,c=tl.split(tl.reshape(ac,(32,2)))
    tl.store(BUF+b*BS+row*32+tl.arange(0,32),(aa|(c<<4)).to(tl.uint8))
@triton.jit
def small_read(BUF,OWN,IX,S,SS:tl.constexpr,BS:tl.constexpr,G:tl.constexpr,KEY:tl.constexpr,ROT:tl.constexpr,AFF:tl.constexpr):
    row=tl.program_id(0);j=tl.program_id(1);z=tl.arange(0,128);b=tl.load(OWN+j);dest=tl.load(IX+j).to(tl.int64)
    c=(tl.load(BUF+b*BS+row*32+z//4).to(tl.int32)>>((z%4)*2))&3
    H=(BUF+b*BS+196608).to(tl.pointer_type(tl.float16));ix=row*(128//G)+z//G
    if AFF:
        a=tl.load(H+2*ix).to(tl.float32);w=tl.load(H+2*ix+1).to(tl.float32);v=c.to(tl.float32)*w+a
    else:v=(c.to(tl.float32)-1.)*tl.load(H+ix).to(tl.float32)
    if ROT:v=had(v,z)
    if KEY:path=row*128+z
    else:path=(row//128)*16384+z*128+(row%128)
    tl.store(S+dest*SS+path,v)
class Tuned:
    def __init__(self,b,L=48):
        self.plan=[];self.offset=[];total=0
        for name in json.loads((R/'pace_compare_plan.json').read_text())['chosen'][:L]:
            axis,rot,g,a=name.split('-');g=int(g);self.offset.append(total)
            self.plan.append((g,axis=='k',rot=='hadamard',a=='1'))
            total+=N//4+N//g*(4 if a=='1' else 2)
        self.raw=torch.empty((b,total),dtype=torch.uint8,device='cuda');self.b=b
    def encode(self,l,s,ix,root):
        small_pack[(N//128,self.b)](s,ix,self.raw[:,self.offset[l]:],s.stride(0),self.raw.stride(0),*self.plan[l],num_warps=4)
    def restore(self,l,s,own,ix,root):
        small_read[(N//128,len(own))](self.raw[:,self.offset[l]:],own,ix,s,s.stride(0),self.raw.stride(0),*self.plan[l],num_warps=4)
def make(tag,b):
    if tag=='tuned':return Tuned(b)
    if tag=='cross':return FactorCheckpoint(b,'factorpower2',30)
    return Checkpoint(b,'sym4',48)
def restore_one(big,small,host,slot):
    from abl2026_timer import direct
    if isinstance(big,Tuned):small.raw.copy_(host[slot:slot+1],non_blocking=True);return
    codes=big.fields[0].shape[1]//big.b
    h=small.bytes-codes;direct(small.raw,host,slot*codes,0,codes)
    direct(small.raw,host,big.b*codes+(0 if big.join else slot*h),codes,h)
@torch.inference_mode()
def unit():
    from pace_compare_formats import candidates,standard4
    torch.manual_seed(567)
    b=4;ix=torch.tensor([2,4,1,3],device='cuda',dtype=torch.int32);own=torch.arange(b,device='cuda',dtype=torch.int32)
    s=torch.randn((b+1,48,128,128),device='cuda');saved=s.clone();root=s[0].half()
    z=Tuned(b);fmts=candidates();chosen=json.loads((R/'pace_compare_plan.json').read_text())['chosen'];results=[]
    for l in [chosen.index(v) for v in sorted(set(chosen))]:
        s.copy_(saved);z.encode(l,s,ix,root);s.zero_();z.restore(l,s,own,ix,root)
        gold=fmts[chosen[l]].fake(saved[ix.long()].transpose(-1,-2)).transpose(-1,-2)
        x=s[ix.long()];err=float((x-gold).norm()/gold.norm());results.append([chosen[l],err]);assert err<.003
    p=Checkpoint(b,'sym4',1);s.copy_(saved);p.encode(0,s,ix,root);s.zero_();p.restore(0,s,own,ix,root)
    ref=standard4().fake(saved[ix.long()].transpose(-1,-2)).transpose(-1,-2);err=float((s[ix.long()]-ref).norm()/ref.norm());assert err<.0001
    print('codec-verified',err,results)
if __name__=='__main__':unit()
