"""Matched natural samples with fixed checkpoint and request-indexed next-token observations."""
import os
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
if os.environ.get('CROSS_PIN_CPUS') == '1':
    os.sched_setaffinity(0, set(range(32,40)))
from wide_observe import Observe
from shock_tasks import plan,question
from vllm import LLM,SamplingParams
from vllm.v1.sample.sampler import Sampler
from transformers import AutoTokenizer
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn
from pathlib import Path
import torch,random,json,uuid,hashlib
R=Path(__file__).resolve().parent
B=int(os.environ['WIDE_B'])
PAUSE=81
END=89
T={}
def watch():
    native=Sampler.forward
    def forward(self,logits,sampling_metadata,*args,**kwargs):
        if T.get('active'):
            ids=[]; target=[]; allrows=[]
            for row,generator in sampling_metadata.generators.items():
                owner=int(generator.initial_seed())-T['seed']
                if not 0<=owner<B: continue
                pos=T['cursor'][owner]; T['cursor'][owner]+=1
                allrows.append((row,owner,pos))
                if T['bank'] is not None:
                    ids.append(row);target.append(T['bank'][owner][pos])
            T['row_owner']={r:o for r,o,p in allrows}
            selected=[v for v in allrows if v[2]>=T.get('score_after',PAUSE)]
            if selected:
                rr=[v[0] for v in selected]; lg=logits[rr].float()
                top=lg.argmax(-1).cpu().tolist()
                for (_,owner,pos),k in zip(selected,top): T['top'][owner].append(k)
            if ids:
                logits=logits.clone();logits[ids]=-float('inf');logits[ids,target]=0.
        return native(self,logits,sampling_metadata,*args,**kwargs)
    Sampler.forward=forward
def engine():
    if torch.cuda.mem_get_info()[0]<45*2**30: raise RuntimeError('free space below isolated budget')
    torch.set_num_threads(2);obs=Observe();old=gdn.fused_recurrent_gated_delta_rule_packed_decode
    gdn.fused_recurrent_gated_delta_rule_packed_decode=lambda **kw:obs(old,**kw)
    watch()
    model=LLM(model='/model',trust_remote_code=True,dtype='bfloat16',language_model_only=True,max_model_len=4096,max_num_seqs=B,max_num_batched_tokens=4096,
              async_scheduling=False,block_size=1600,enable_prefix_caching=True,kv_cache_dtype='fp8',mamba_ssm_cache_dtype='bfloat16',gpu_memory_utilization=.78,kv_cache_memory_bytes=int(os.environ['WIDE_CACHE_MIB'])*2**20,
              distributed_executor_backend='uni',disable_log_stats=True,attention_backend='TRITON_ATTN',linear_backend='cutlass',enable_flashinfer_autotune=False,
              compilation_config={'cudagraph_capture_sizes':[1,B],'max_cudagraph_capture_size':B})
    tok=AutoTokenizer.from_pretrained('/model',local_files_only=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    items,examples=plan(); choose=[]
    for suite in ('ARC-Challenge','MMLU-Pro'):
        choose.extend([x for x in items if x['suite']==suite][:16])
    random.Random(9018).shuffle(choose)
    prompts=[]
    for j,x in enumerate(choose):
        pool=examples.copy();random.Random(71314+j).shuffle(pool)
        tail=enc('\nNow solve this question. Explain your reasoning.\n'+question(x)+'\nAnswer:\n')
        dem=enc('Examples:\n'+'\n\n'.join(question(v)+'\nAnswer: '+chr(65+int(v['answer'])) for v in pool))
        assert len(dem)+len(tail)>=3200
        pr=dem[:3200-len(tail)]+tail+enc('Let');assert len(pr)==3201
        prompts.append(dict(suite=x['suite'],id=x['id'],tokens=pr,sha=hashlib.sha256(str(pr).encode()).hexdigest()))
    return model,obs,prompts
def run(model,obs,j,p,at_pause,bank=None):
    q={'prompt_token_ids':p['tokens']}
    model.generate([q],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
    obs.reset(); e=model.llm_engine;seed=324227+j*64;ids=[];obsdata=None;last={}
    T.update(active=True,bank=bank,seed=seed,cursor=[0]*B,top=[[] for _ in range(B)])
    for i in range(B):
        rid=uuid.uuid4().hex;ids.append(rid)
        e.add_request(rid,q,SamplingParams(max_tokens=END,ignore_eos=True,temperature=.85,top_p=.95,seed=seed+i))
    seen={}
    while len(seen)<B:
        for z in e.step():
            if z.outputs:seen[z.request_id]=len(z.outputs[0].token_ids)
    assert set(seen.values())=={1}
    for n in range(2,END+1):
        out=e.step()
        assert len(out)==B and all(len(z.outputs[0].token_ids)==n for z in out)
        if n==PAUSE:obsdata=at_pause(obs.current(B))
        if n==END:last={z.request_id:list(z.outputs[0].token_ids) for z in out}
    assert not e.has_unfinished_requests() and all(v==END for v in T['cursor'])
    T['active']=False;words=[last[rid] for rid in ids]
    if bank is not None:assert words==bank
    return words,T['top'],obsdata
def fingerprint(layers):
    parts=[]
    for s in layers[::6]:
        st=s['state'];ix=s['saved'].long()
        grid=st.reshape(len(st),-1) if st[0].is_contiguous() else None
        if grid is None: vals=st.index_select(0,ix).reshape(B,-1)[:,::32749]
        else:vals=grid[ix[:,None],torch.arange(0,786432,32749,device='cuda')[None,:]]
        parts.append(vals.float())
    return torch.cat(parts,1).cpu()
def permutation(j):
    g=torch.Generator().manual_seed(226189+j);return torch.randperm(B,generator=g)
def writejson(p,data):
    tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(data));tmp.replace(p)
