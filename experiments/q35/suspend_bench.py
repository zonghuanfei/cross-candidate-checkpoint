"""Suspend and restore actual states of all live 27B recurrent layers. Timings include the real host round trip."""
import sys,os,json,time,uuid,statistics,random,gc
from pathlib import Path
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from vllm import LLM,SamplingParams
from transformers import AutoTokenizer
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn
import torch
from live_fork import reorder,seed
from checkpoint_gpu import Checkpoint
R=Path(__file__).resolve().parent;SRC=(R / 'inputs')
class Observe:
    def __init__(self):self.layers={}
    @torch.inference_mode()
    def reset(self):
        for s in self.layers.values():s['time'].fill_(-1);s['bad'].zero_()
    def __call__(self,native,**kw):
        b=len(kw['mixed_qkv'])
        if b not in (16,32):return native(**kw)
        al=kw['A_log'];ids=kw['ssm_state_indices'];state=kw['initial_state'];key=(al.data_ptr(),b);dev=al.device
        if key not in self.layers:
            self.layers[key]=dict(time=torch.full((1,),-1,device=dev,dtype=torch.int32),bad=torch.zeros(1,device=dev,dtype=torch.int32),saved=torch.empty(b,device=dev,dtype=torch.int32),mapping=torch.empty(b,device=dev,dtype=torch.int32),root=torch.empty(48,128,128,device=dev,dtype=torch.bfloat16),state=state)
        s=self.layers[key];reorder[(1,)](ids,s['saved'],s['time'],s['mapping'],s['bad'],b,2**29,num_warps=4)
        seed[(48,16)](state,ids,s['root'],s['time'],state.stride(0),num_warps=4)
        return native(**kw)
    def current(self,b):
        layers=[s for (k,n),s in self.layers.items() if n==b];assert len(layers)==48
        assert len({int(s['time']) for s in layers})==1 and all(int(s['bad'])==0 for s in layers)
        assert all(int(s['saved'].min())>0 and len(s['saved'].unique())==b for s in layers)
        return layers
def sync():torch.cuda.synchronize()
@torch.inference_mode()
def timing(layers,b,tag,truth,reps=5,partial=False):
    snap=Checkpoint(b,tag,48);host=torch.empty_like(snap.raw,device='cpu',pin_memory=True);owners=torch.arange(b,device='cuda',dtype=torch.int32)
    index=[s['saved'].long() for s in layers]
    def original():
        for s,ids,real in zip(layers,index,truth):s['state'].index_copy_(0,ids,real)
    dur=[]
    for k in range(reps+1):
        original();sync();t=time.perf_counter()
        for l,s in enumerate(layers):snap.encode(l,s['state'],s['saved'],s['root'])
        sync();enc=time.perf_counter()
        host.copy_(snap.raw,non_blocking=True);sync();sent=time.perf_counter()
        if k==0:
            snap.raw.zero_()
            for s,ids in zip(layers,index):s['state'].index_fill_(0,ids,0.)
            sync()
        z=time.perf_counter()
        snap.raw.copy_(host,non_blocking=True);sync();received=time.perf_counter()
        for l,s in enumerate(layers):snap.restore(l,s['state'],owners,s['saved'],s['root'])
        sync();end=time.perf_counter()
        if k:dur.append([(enc-t)*1000,(sent-enc)*1000,(received-z)*1000,(end-received)*1000,((sent-t)+(end-z))*1000])
    ee=nn=0.
    for s,ids,real in zip(layers,index,truth):
        z=s['state'].index_select(0,ids);ee+=float((z-real).square().sum());nn+=float(real.square().sum())
    row=dict(tag=tag,b=b,bytes=host.numel(),bpv=host.numel()*8/(b*48*48*128*128),times_ms=dur,median_ms=[statistics.median(p[i] for p in dur) for i in range(5)],state_relative=(ee/nn)**.5)
    if partial:
        from partial_restore import measured
        row['cold_partial']=measured(snap,host,layers,truth)
    original();del snap,host;sync()
    return row
def main():
    torch.set_num_threads(2)
    if torch.cuda.mem_get_info()[0]<48*2**30:raise RuntimeError('reserve')
    from other_state import Other
    extra=Other();rt=Observe();old=gdn.fused_recurrent_gated_delta_rule_packed_decode;gdn.fused_recurrent_gated_delta_rule_packed_decode=lambda **kw:rt(old,**kw)
    llm=LLM(model='/model',trust_remote_code=True,dtype='bfloat16',language_model_only=True,max_model_len=14336,max_num_seqs=32,max_num_batched_tokens=4096,async_scheduling=False,block_size=1568,enable_prefix_caching=True,
       kv_cache_dtype='fp8',mamba_ssm_cache_dtype='float32',gpu_memory_utilization=.38,kv_cache_memory_bytes=7*2**30,distributed_executor_backend='uni',disable_log_stats=True,attention_backend='TRITON_ATTN',linear_backend='cutlass',enable_flashinfer_autotune=False,compilation_config={'cudagraph_capture_sizes':[1,2,4,8,16,32],'max_cudagraph_capture_size':32})
    tok=AutoTokenizer.from_pretrained('/model',local_files_only=True);e=llm.llm_engine;docs=json.loads((SRC/'documents.json').read_text())
    dest=R/'suspend_bench.json';partial=dest.with_suffix('.partial');rows=json.loads(partial.read_text()) if partial.exists() else []
    if dest.exists():return
    for j,b,N in [(2,16,3136),(3,32,12544),(3,16,12544),(2,32,3136)]:
        doc=docs[j];pr=tok.encode('Read this document and answer.\n'+doc['body'],add_special_tokens=False)[:N]+tok.encode('\nQuestion: '+doc['questions'][0]+'\nExplain why. Answer:',add_special_tokens=False)
        llm.generate([{'prompt_token_ids':pr}],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False);rt.reset();seen={};keys=[]
        for i in range(b):
            key=uuid.uuid4().hex;keys.append(key);e.add_request(key,{'prompt_token_ids':pr},SamplingParams(max_tokens=96,ignore_eos=True,temperature=.85,top_p=.95,seed=924110+j*60+i))
        while len(seen)<b:
            for o in e.step():
                if o.outputs:seen[o.request_id]=len(o.outputs[0].token_ids)
        assert max(seen.values())==min(seen.values())==1
        for t in range(1,81):
            outs=e.step();assert len(outs)==b
            if t not in (16,80):continue
            layers=rt.current(b);truth=[s['state'].index_select(0,s['saved'].long()) for s in layers]
            try:other=extra.measure(rt,b,N)
            except (RuntimeError,AssertionError,KeyError) as issue:other={'error':repr(issue)}
            tags=['sym4','alone4','anchor4','alone2','axis16_2','axis16_3','axishdr8_2','fithdr8_2']
            random.Random(31011+j+t+b).shuffle(tags)
            for tag in tags:
                if any(v['b']==b and v['N']==N and v['t']==t and v['tag']==tag for v in rows):continue
                data=timing(layers,b,tag,truth,partial=(t==80 and tag in ('sym4','anchor4','fithdr8_2','axis16_3')));data.update(N=N,t=t,id=doc['id'],private_kv_and_conv=other);rows.append(data)
                partial.write_text(json.dumps(rows));print(b,N,t,tag,round(data['bpv'],3),[round(x,1) for x in data['median_ms']],round(data['state_relative'],4),flush=True)
            del truth
        history={}
        while e.has_unfinished_requests():
            for obj in e.step():
                if obj.finished:history[obj.request_id]=list(obj.outputs[0].token_ids)
        from resume_replay import compare
        jp=R/'resume_replay.json'
        rr=json.loads(jp.read_text()) if jp.exists() else []
        if not any(v['N']==N and v['b']==b for v in rr):
            replay=compare(llm,pr,[history[k] for k in keys],N,b);rr.append(dict(N=N,b=b,records=replay))
            jp.write_text(json.dumps(rr));print('suffix rebuild',N,b,[(z['t'],z['keep'],round(z['median'],2),z['cached_min']) for z in replay],flush=True)
    partial.replace(dest)
if __name__=='__main__':main()
