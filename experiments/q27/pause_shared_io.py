"""One common branch-contiguous representation of the untouched convolution and KV suffix."""
import torch,triton,triton.language as tl
from math import prod
from other_state import move_kv

@triton.jit
def conv_copy(ADDR,IDX,MAP,RAW,STR:tl.constexpr,D1:tl.constexpr,D2:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,
              E:tl.constexpr,PITCH:tl.constexpr,START:tl.constexpr,ROW,SINGLE:tl.constexpr,
              IN:tl.constexpr,TILE:tl.constexpr):
    block=tl.program_id(0);layer=tl.program_id(1);row=tl.program_id(2)
    orig=ROW if SINGLE else row
    can=tl.load(MAP+orig); buf=0 if SINGLE else can
    ids=tl.load(IDX+layer).to(tl.pointer_type(tl.int32));slot=tl.load(ids+can).to(tl.int64)
    bank=tl.load(ADDR+layer).to(tl.pointer_type(tl.uint8))
    i=block*TILE+tl.arange(0,TILE);elem=i//E
    loc=bank+slot*STR*E+((elem//D2)*S1+(elem%D2)*S2)*E+i%E
    ptr=RAW+buf*PITCH+layer*(D1*D2*E)+i
    if IN:tl.store(loc,tl.load(ptr,mask=i<D1*D2*E,other=0),mask=i<D1*D2*E)
    else:tl.store(ptr,tl.load(loc,mask=i<D1*D2*E,other=0),mask=i<D1*D2*E)

@triton.jit
def kv_copy(ADDR,TAB,MAP,RAW,START:tl.constexpr,COUNT:tl.constexpr,OFFSET:tl.constexpr,PITCH:tl.constexpr,
            BS:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,TS:tl.constexpr,
            ROW, SINGLE:tl.constexpr,IN:tl.constexpr):
    tok=tl.program_id(0);layer=tl.program_id(1);row=tl.program_id(2)
    orig=ROW if SINGLE else row
    can=tl.load(MAP+orig);buf=0 if SINGLE else can
    bank=tl.load(ADDR+layer).to(tl.pointer_type(tl.uint8))
    tab=tl.load(TAB+layer).to(tl.pointer_type(tl.int32));pos=START+tok
    ix=tl.load(tab+orig*TS+pos//BS).to(tl.int64)
    z=tl.arange(0,1024)
    a=bank+ix*S0+(pos%BS)*S1+(z//256)*S2+z%256
    v=RAW+buf*PITCH+OFFSET+(layer*COUNT+tok)*1024+z
    if IN:tl.store(a,tl.load(v))
    else:tl.store(v,tl.load(a))

class Side:
    def __init__(self, aux,obs,layers,b,count,start=3136):
        self.b=b;self.n=count;self.start=start
        keys=[p for (p,n) in obs.layers if n==b]
        conv=[aux.conv[p] for p in keys];cv=conv[0]
        assert cv.ndim==3 and all((c.shape[1:],c.stride(),c.dtype)==(cv.shape[1:],cv.stride(),cv.dtype) for c in conv)
        self.map=layers[0]['mapping']
        ix=[l['saved'] for l in layers]
        inds=[v for (_,n),v in aux.attn.items() if n==b]
        kv=[s[name] for s in inds for name in ['k','v']]
        tables=[s['tab'] for s in inds for _ in range(2)]
        assert len(ix)==len(conv)==48 and len(kv)==32
        assert ix[0].dtype==tables[0].dtype==torch.int32
        assert all(x.stride()==kv[0].stride() and x.shape[2:]==(4,256) and x.stride(3)==1 for x in kv)
        def ptrs(a):return torch.tensor([v.data_ptr() for v in a],dtype=torch.int64,device='cuda')
        self.cp=ptrs(conv);self.ip=ptrs(ix);self.kp=ptrs(kv);self.tp=ptrs(tables)
        self.cc=cv[0].numel()*cv.element_size()
        self.off=48*self.cc;self.pitch=self.off+32*count*1024
        self.cs=(cv.stride(0),*cv.shape[1:],*cv.stride()[1:],cv.element_size())
        self.ks=(kv[0].shape[1],*kv[0].stride()[:3],tables[0].stride(0))
        self.raw=torch.empty((b,self.pitch),device='cuda',dtype=torch.uint8)
        self.host=torch.empty_like(self.raw,device='cpu',pin_memory=True)
    def move(self,inward,row=0,single=False):
        b=1 if single else self.b
        conv_copy[(triton.cdiv(self.cc,512),48,b)](self.cp,self.ip,self.map,self.raw,*self.cs,self.pitch,self.start,row,single,inward,512,num_warps=4)
        kv_copy[(self.n,32,b)](self.kp,self.tp,self.map,self.raw,self.start,self.n,self.off,self.pitch,*self.ks,row,single,inward,num_warps=4)
    def validate(self,extra):
        extra.move(False);self.move(False)
        m=self.map.long()
        for j,(kind,z,n,_,_) in enumerate(extra.entries):
            size=n//self.b
            ref=extra.raw[z:z+n].view(self.b,size)
            off=j*self.cc if kind=='conv' else self.off+(j-48)*self.n*1024
            test=self.raw[:,off:off+size]
            if kind=='kv':test=test.index_select(0,m)
            assert torch.equal(test,ref),(j,kind,off,size,self.cs,self.ks)
