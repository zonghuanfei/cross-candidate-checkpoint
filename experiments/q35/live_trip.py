"""Time an actual engine.step after suspending/restoring all private GPU states retained by a same-prompt cohort."""
import os
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
if os.environ.get('CROSS_PIN_CPUS') == '1':
    os.sched_setaffinity(0, set(range(32,40)))
from suspend_bench import Observe,R,SRC
from other_state import Other,move_kv
from factor_checkpoint import FactorCheckpoint
from checkpoint_gpu import Checkpoint
from vllm import LLM,SamplingParams
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn
from transformers import AutoTokenizer
import json,uuid,random,time,torch,statistics
class Extra:
    def __init__(self,aux,obs,b,N):
        self.N=N;self.b=b;self.entries=[];off=0
        for (ptr,n),s in obs.layers.items():
            if n!=b:continue
            obj=aux.conv[ptr];sz=b*obj[0].numel()*obj.element_size();self.entries.append(('conv',off,sz,obj,s['saved'].long()));off+=sz
        layers=[z for (_,n),z in aux.attn.items() if n==b];counts={int(s['length'].min())-N for s in layers}|{int(s['length'].max())-N for s in layers};assert len(counts)==1
        self.count=counts.pop();assert 0<self.count<1568
        for s in layers:
            for obj in [s['k'],s['v']]:
                n=b*self.count*1024;self.entries.append(('kv',off,n,obj,s['tab']));off+=n
        assert len(self.entries)==80
        self.raw=torch.empty(off,dtype=torch.uint8,device='cuda');self.host=torch.empty_like(self.raw,device='cpu',pin_memory=True)
    def move(self,inward):
        for t,z,n,obj,ix in self.entries:
            seg=self.raw[z:z+n]
            if t=='conv':
                f=seg.view(obj.dtype).view((self.b,)+tuple(obj.shape[1:]))
                if inward:obj.index_copy_(0,ix,f)
                else:torch.index_select(obj,0,ix,out=f)
            else:move_kv[(self.count,self.b)](obj,ix,seg,self.N,self.count,obj.shape[1],obj.stride(0),obj.stride(1),obj.stride(2),ix.stride(0),inward,num_warps=4)
@torch.inference_mode()
def run():
    torch.set_num_threads(2);aux=Other();obs=Observe();old=gdn.fused_recurrent_gated_delta_rule_packed_decode;gdn.fused_recurrent_gated_delta_rule_packed_decode=lambda **kw:obs(old,**kw)
    if torch.cuda.mem_get_info()[0]<46*2**30:raise RuntimeError('reserve')
    llm=LLM(model='/model',trust_remote_code=True,dtype='bfloat16',language_model_only=True,max_model_len=14336,max_num_seqs=32,max_num_batched_tokens=4096,async_scheduling=False,
        block_size=1568,enable_prefix_caching=True,kv_cache_dtype='fp8',mamba_ssm_cache_dtype='float32',gpu_memory_utilization=.38,kv_cache_memory_bytes=8*2**30,distributed_executor_backend='uni',disable_log_stats=True,attention_backend='TRITON_ATTN',linear_backend='cutlass',enable_flashinfer_autotune=False,compilation_config={'cudagraph_capture_sizes':[1,2,4,8,16,32],'max_cudagraph_capture_size':32})
    e=llm.llm_engine;tk=AutoTokenizer.from_pretrained('/model',local_files_only=True);docs=json.loads((SRC/'documents.json').read_text());out=R/'live_trip.json';part=out.with_suffix('.partial');rows=[]
    for j,N in [(1,3136),(4,12544)]:
        doc=docs[j];p=tk.encode('Read this document and answer.\n'+doc['body'],add_special_tokens=False)[:N]+tk.encode('\nQuestion: '+doc['questions'][0]+'\nExplain why. Answer:',add_special_tokens=False)
        llm.generate([{'prompt_token_ids':p}],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
        for b in [16,32]:
            modes=['anchor2','anchor3','factorpower2'];stores={t:(FactorCheckpoint if t.startswith('factor') else Checkpoint)(b,t,48) for t in modes};owners=torch.arange(b,device='cuda',dtype=torch.int32)
            host={t:torch.empty_like(x.raw,device='cpu',pin_memory=True) for t,x in stores.items()};timed=[]
            for k in range(4):
                tags=modes+['resident'];random.Random(471821+97*b+k+j).shuffle(tags)
                for t in tags:
                    obs.reset();ids=[];seen={};torch.cuda.synchronize();begin=time.perf_counter()
                    for i in range(b):
                        rid=uuid.uuid4().hex;ids.append(rid);e.add_request(rid,{'prompt_token_ids':p},SamplingParams(max_tokens=83,ignore_eos=True,temperature=.85,top_p=.95,seed=47141+j*64+i))
                    while len(seen)<b:
                        for z in e.step():
                            if z.outputs:seen[z.request_id]=len(z.outputs[0].token_ids)
                    assert min(seen.values())==max(seen.values())==1
                    for step in range(80):batch=e.step()
                    assert len(batch)==b and all(len(z.outputs[0].token_ids)==81 for z in batch)
                    layers=obs.current(b) if t!='resident' else ();extra=Extra(aux,obs,b,N) if t!='resident' else None
                    torch.cuda.synchronize();tick=time.perf_counter()
                    if t!='resident':
                        snap=stores[t]
                        for l,s in enumerate(layers):snap.encode(l,s['state'],s['saved'],s['root'])
                        extra.move(False);host[t].copy_(snap.raw,non_blocking=True);extra.host.copy_(extra.raw,non_blocking=True);torch.cuda.synchronize()
                    split=time.perf_counter()
                    if t!='resident':
                        snap.raw.copy_(host[t],non_blocking=True);extra.raw.copy_(extra.host,non_blocking=True)
                        for l,s in enumerate(layers):snap.restore(l,s['state'],owners,s['saved'],s['root'])
                        extra.move(True)
                    batch=e.step();torch.cuda.synchronize();end=time.perf_counter()
                    assert len(batch)==b and all(len(z.outputs[0].token_ids)==82 for z in batch)
                    if k:rows.append(dict(doc=j,N=N,b=b,mode=t,rep=k,until_next_ms=(end-tick)*1000,resume_to_next_ms=(end-split)*1000,episode_to_next_ms=(end-begin)*1000,checkpoint_bytes=host[t].numel()+extra.host.numel() if t!='resident' else 0))
                    while e.has_unfinished_requests():e.step()
                    part.write_text(json.dumps(rows));print(j,b,k,t,round((end-tick)*1000,2),round((end-begin)*1000,1),flush=True)
            del stores,host
    part.replace(out)
if __name__=='__main__':run()
