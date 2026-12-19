"""Host transfer for unchanged private KV suffix and conv slots. The identical full prefix stays resident."""
import torch,triton,triton.language as tl,time,statistics
import vllm.v1.attention.backends.triton_attn as back
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as mod
@triton.jit
def move_kv(BANK,TAB,BUF,START:tl.constexpr,LEN:tl.constexpr,BS:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,TS:tl.constexpr,RESTORE:tl.constexpr):
    t=tl.program_id(0);b=tl.program_id(1);idx=tl.arange(0,1024);h=idx//256;d=idx%256
    pos=START+t;block=tl.load(TAB+b*TS+pos//BS).to(tl.int64);offset=block*S0+(pos%BS)*S1+h*S2+d
    addr=(b*LEN+t)*1024+idx
    if RESTORE:tl.store(BANK+offset,tl.load(BUF+addr))
    else:tl.store(BUF+addr,tl.load(BANK+offset))
class Other:
    def __init__(self):
        self.conv={};self.attn={}
        previous=mod.QwenGatedDeltaNetAttention._forward_core_decode_non_spec
        def layer(op,*args,**kw):
            self.conv[op.A_log.data_ptr()]=op.kv_cache[0]
            return previous(op,*args,**kw)
        mod.QwenGatedDeltaNetAttention._forward_core_decode_non_spec=layer
        native=back.unified_attention
        def hook(**kw):
            k,v,tab,lens=kw['k'],kw['v'],kw['block_table'],kw['seqused_k'];b=len(kw['q'])
            if b==int(__import__('os').environ['WIDE_B']) and kw['max_seqlen_q']==1 and len(lens)==b:
                key=(k.data_ptr(),b)
                if key not in self.attn:self.attn[key]=dict(k=k.view(torch.uint8),v=v.view(torch.uint8),tab=torch.empty_like(tab),length=torch.empty_like(lens))
                s=self.attn[key];s['tab'].copy_(tab);s['length'].copy_(lens)
            return native(**kw)
        back.unified_attention=hook
    @torch.inference_mode()
    def measure(self,rt,b,N,reps=4):
        states=[(self.conv[ptr],s['saved'].long()) for (ptr,n),s in rt.layers.items() if n==b];layers=[s for (_,n),s in self.attn.items() if n==b]
        assert len(states)==48 and len(layers)==16,(len(states),len(layers))
        lens={int(s['length'].min()) for s in layers}|{int(s['length'].max()) for s in layers};assert len(lens)==1,lens
        count=lens.pop()-N;assert 0<count<1568,count
        entries=[];offset=0
        for conv,ids in states:
            n=b*conv[0].numel()*conv.element_size();entries.append(('conv',offset,n,conv,ids));offset+=n
        conv_bytes=offset
        for layer in layers:
            tab=layer['tab']
            for bank in [layer['k'],layer['v']]:
                assert bank.shape[2:]==(4,256) and bank.stride(-1)==1,bank.shape
                n=b*count*1024;entries.append(('kv',offset,n,bank,tab));offset+=n
        raw=torch.empty(offset,dtype=torch.uint8,device='cuda');host=torch.empty_like(raw,device='cpu',pin_memory=True);tlog=[]
        def transfer(restore):
            for tag,z,n,obj,ix in entries:
                sl=raw[z:z+n]
                if tag=='conv':
                    buf=sl.view(obj.dtype).view((b,)+tuple(obj.shape[1:]))
                    if restore:obj.index_copy_(0,ix,buf)
                    else:torch.index_select(obj,0,ix,out=buf)
                else:move_kv[(count,b)](obj,ix,sl,N,count,obj.shape[1],obj.stride(0),obj.stride(1),obj.stride(2),ix.stride(0),restore,num_warps=4)
        for rep in range(reps+1):
            torch.cuda.synchronize();t=time.perf_counter();transfer(False);host.copy_(raw,non_blocking=True);torch.cuda.synchronize();m=time.perf_counter()
            if rep==0:raw.zero_();torch.cuda.synchronize()
            z=time.perf_counter();raw.copy_(host,non_blocking=True);transfer(True);torch.cuda.synchronize();end=time.perf_counter()
            if rep:tlog.append([(m-t)*1000,(end-z)*1000,((m-t)+(end-z))*1000])
        return dict(prefix_resident=N,private_tokens=count,conv_bytes=conv_bytes,kv_bytes=offset-conv_bytes,bytes=offset,ms=tlog,median_ms=statistics.median(x[2] for x in tlog))
