"""Author PACE-4 CUDA step on the diverging paths. Branch-major storage permits one-branch DMA."""
from live_pace import init_packed,SlotLayout,Quantizer
from live_fork import reorder
from abl2026_timer import copy2
import torch,triton,triton.language as tl
@triton.jit
def reset_meta(P,BS:tl.constexpr,WORD:tl.constexpr,HEAD:tl.constexpr):
    r=tl.program_id(0);h=tl.arange(0,64)
    tl.store((P+r*BS+WORD).to(tl.pointer_type(tl.int32))+h,0,mask=h<HEAD)
class GroupActive:
    def __init__(self,group):
        self.group=group
        self.layout=SlotLayout(Quantizer(4,'k',64),48,16,128,128,m=8,buffer_bits=8)
        w=self.layout.nbytes
        from wide_storage import arena
        self.big=arena(group).view(torch.uint8).reshape(-1)[:(group+1)*48*w].view(group+1,48,w)
        self.small=torch.zeros((2,48,w),device='cuda',dtype=torch.uint8)
        self.single_time=torch.zeros(1,device='cuda',dtype=torch.int32)
        self.layers={};self.bykey={}
        self.fld=[(self.layout.fields[k][0],self.layout.fields[k][3]) for k in ('S','SC')]
        self.compact=sum(n for _,n in self.fld)
    def reset(self):
        self.single_time.zero_()
        for _,z in self.layers.items():z['time'].fill_(-1);z['bad'].zero_()
    def __call__(self,orig,**kw):
        b=len(kw['mixed_qkv'])
        if b not in (1,self.group):return orig(**kw)
        al=kw['A_log'];ptr=al.data_ptr()
        if ptr not in self.bykey:self.bykey[ptr]=len(self.bykey)
        l=self.bykey[ptr];assert l<48
        ix=kw['ssm_state_indices'];key=(ptr,b)
        if key not in self.layers:
            arena=self.big if b==self.group else self.small
            self.layers[key]=dict(v=self.layout.views(arena[:,l,:]),time=torch.full((1,),-1,dtype=torch.int32,device='cuda'),bad=torch.zeros(1,device='cuda',dtype=torch.int32),saved=torch.empty(b,dtype=torch.int32,device='cuda'),mapping=torch.empty(b,dtype=torch.int32,device='cuda'))
        s=self.layers[key];v=s['v'];src=kw['initial_state']
        if b==self.group:
            reorder[(1,)](ix,s['saved'],s['time'],s['mapping'],s['bad'],b,2**29,num_warps=4)
            time=s['time'];dest=(s['mapping']+1).contiguous()
        else:time=self.single_time;dest=torch.ones_like(ix,dtype=torch.int32)
        fs=[v[n] for n in ('S','SC','GCUR','NPTR')]
        init_packed[(b,48,32)](src,ix,time,*fs,src.stride(0),*[u.stride(0) for u in fs],64,8,num_warps=4)
        x=kw['mixed_qkv'];q,k,val=x.split([2048,2048,6144],dim=-1)
        self.layout.step(v,dest,q.reshape(b,16,128),k.reshape(b,16,128),val.reshape(b,48,128),kw['out'].view(b,48,128),128**-.5,gate=(kw['a'],kw['b'],al,kw['dt_bias']))
        return kw['out'],src
    def boundary(self):
        assert len(self.bykey)==48
        used=int(next(s for (_,b),s in self.layers.items() if b==self.group)['v']['NPTR'][1,0])
        assert 0<=used<self.layout.m
        for (_,b),s in self.layers.items():
            if b!=self.group: continue
            assert not s['bad'].item() and (s['v']['NPTR'][1:]==used).all(), ('inconsistent slot counters',used)
            if not used: assert (s['v']['GCUR'][1:]==0).all()
        self.prepare_tail(used)
    def prepare_tail(self,used):
        self.pending_count=used
        if getattr(self,'allocated_count',None)==used:return
        self.allocated_count=used
        self.extra_fields=[]
        stride=0
        if used:
            for name in ('GCUR','GB','KBS','UBS','KB','UB'):
                _,dt,shape,_=self.layout.fields[name]
                shape=list(shape)
                if name!='GCUR':shape[1]=used
                n=torch.empty((),dtype=dt).element_size()
                for k in shape:n*=k
                self.extra_fields.append((name,dt,shape,stride,n))
                stride+=n
        self.tail_width=stride
        if stride:
            self.tail_device=torch.empty((self.group,48,stride),device='cuda',dtype=torch.uint8)
            self.tail_host=torch.empty_like(self.tail_device,device='cpu',pin_memory=True)
        print('packed active pending updates',used,'tail bytes/layer per branch',stride,flush=True)
    def transfer(self,host,keep,slot,save,full=None,skip_core=False):
        arr=self.big[1:] if save or keep==self.group else self.small[1:]
        b=self.group if save else keep
        if full is not None:
            h=full if b==self.group else full[slot:slot+1]
            if save:h.copy_(arr,non_blocking=True)
            else:arr.copy_(h,non_blocking=True)
            if not save and b==1:self.single_time.fill_(1)
            return
        h=host if b==self.group else host[slot:slot+1]
        cur=0
        for off,width in ([] if skip_core else self.fld):
            a=arr.data_ptr()+off;t=h.data_ptr()+cur;w=self.layout.nbytes;c=self.compact
            if save:e=copy2(t,c,a,w,width,b*48,2,torch.cuda.current_stream().cuda_stream)
            else:e=copy2(a,w,t,c,width,b*48,1,torch.cuda.current_stream().cuda_stream)
            if e:raise RuntimeError(('DMA',e))
            cur+=width
        used=self.pending_count
        views=self.layout.views(arr.view(b*48,self.layout.nbytes))
        if used:
            scratch=self.tail_device[:b].view(b*48,self.tail_width)
            pinned=self.tail_host if b==self.group else self.tail_host[slot:slot+1]
            dev=self.tail_device[:b]
            if not save:dev.copy_(pinned,non_blocking=True)
            for name,dt,shape,off,n in self.extra_fields:
                t=scratch[:,off:off+n].view(dt).view(b*48,*shape)
                field=views[name] if name=='GCUR' else views[name][:,:,:used]
                if save:t.copy_(field)
                else:field.copy_(t)
            if save:pinned.copy_(dev,non_blocking=True)
        if not save:
            if not used:views['GCUR'].zero_()
            views['NPTR'].fill_(used)
            if b==1:self.single_time.fill_(1)
