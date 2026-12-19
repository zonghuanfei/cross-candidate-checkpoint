"""Budgeted multi-sample reasoning with held public labels. A question is one independent observation."""
from pathlib import Path
import os,sys,json,uuid,random,hashlib,statistics,collections
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from vllm import LLM,SamplingParams
from vllm.v1.sample.sampler import Sampler
from transformers import AutoTokenizer
import torch
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn
from live_fork import Fork
R=Path(__file__).resolve().parent
ACTIVE={}
LETTERS='ABCDEFGHIJ'
def patch(mode):
    if mode.startswith(('pause_','repeat_')):
        from suspend_bench import Observe
        from checkpoint_gpu import Checkpoint
        rt=Observe()
        rt.checkpoints={}
        rt.tag=mode.split('_',1)[1]
        def compress(b):
            if b not in rt.checkpoints:rt.checkpoints[b]=Checkpoint(b,rt.tag,48)
            snap=rt.checkpoints[b];owner=torch.arange(b,device='cuda',dtype=torch.int32)
            for i,s in enumerate(rt.current(b)):
                snap.encode(i,s['state'],s['saved'],s['root']);snap.restore(i,s['state'],owner,s['saved'],s['root'])
        rt.compress=compress
    elif mode.startswith('pace'):
        from live_pace import Pace
        rt=Pace(mode)
    elif mode.startswith(('center','represent','spare','project')):
        from live_center import Center
        import re
        rt=Center(mode);rt.build_table(16);rt.build_table(32)
        old=gdn.QwenGatedDeltaNetAttention._forward_core_decode_non_spec
        def branch(layer,*args,**kw):
            rt.current_layer=int(re.search(r'layers\.(\d+)\.',layer.prefix).group(1))
            return old(layer,*args,**kw)
        gdn.QwenGatedDeltaNetAttention._forward_core_decode_non_spec=branch
    else:rt=Fork(mode)
    orig=gdn.fused_recurrent_gated_delta_rule_packed_decode
    gdn.fused_recurrent_gated_delta_rule_packed_decode=lambda **kw:rt(orig,**kw)
    return rt
def sampler():
    old=Sampler.forward
    def call(self,logits,sampling_metadata,*args,**kw):
        if ACTIVE.get('on'):
            a=ACTIVE;edits=[];idx=[];bank=a.get('bank')
            for row,gen in sampling_metadata.generators.items():
                who=int(gen.initial_seed())-a['seed']
                if not 0<=who<a['b']:continue
                p=a['pos'][who];a['pos'][who]+=1
                if p<a['budget']:
                    if bank is not None:edits.append((row,bank[who][p]))
                elif p<a['budget']+len(a['delimiter']):edits.append((row,a['delimiter'][p-a['budget']]))
                elif p==a['budget']+len(a['delimiter']):idx.append((row,who))
            if idx:
                rows=[r for r,i in idx];labels=a['ids'][:a['nopt']];flat=[v for pair in labels for v in pair]
                l=logits[rows][:,flat].float().reshape(len(rows),len(labels),2).logsumexp(-1).cpu().tolist()
                for (r,i),values in zip(idx,l):
                    a['scores'][i]=values;edits.append((r,labels[max(range(len(values)),key=values.__getitem__)][0]))
            if edits:
                rr,tt=zip(*edits);rr=torch.tensor(rr,device=logits.device);tt=torch.tensor(tt,device=logits.device)
                logits=logits.clone();logits[rr]=-float('inf');logits[rr,tt]=0.
        return old(self,logits,sampling_metadata,*args,**kw)
    Sampler.forward=call
def plan():
    src=json.loads((R / 'inputs' / 'held_questions.json').read_text());rng=random.Random(571043)
    items=[];examples=[]
    for name in ['ARC-Challenge','MMLU-Pro']:
        part=[z for z in src if z['suite']==name];rng.shuffle(part)
        items+=part[:24];examples+=part[24:120]
    rng.shuffle(items);rng.shuffle(examples)
    assert len(set((z['suite'],z['id']) for z in items))==48
    return items,examples
def question(z):
    return z['text']+'\n'+'\n'.join(LETTERS[i]+'. '+o for i,o in enumerate(z['options']))
def main(mode):
    path=R/('tasks_'+mode+'.json')
    if path.exists():return
    if torch.cuda.mem_get_info()[0]<45*2**30:raise RuntimeError('reserve')
    sampler();rt=patch(mode)
    m=LLM(model='/model',trust_remote_code=True,dtype='bfloat16',language_model_only=True,max_model_len=4096,max_num_seqs=32,max_num_batched_tokens=4096,async_scheduling=False,block_size=1568,
      enable_prefix_caching=True,kv_cache_dtype='fp8',mamba_ssm_cache_dtype='bfloat16' if mode=='native16' else 'float32',gpu_memory_utilization=.39,kv_cache_memory_bytes=7*2**30,
      distributed_executor_backend='uni',disable_log_stats=True,attention_backend='TRITON_ATTN',linear_backend='cutlass',enable_flashinfer_autotune=False,
      compilation_config={'cudagraph_capture_sizes':[1,2,4,8,16,32],'max_cudagraph_capture_size':32})
    tok=AutoTokenizer.from_pretrained('/model',local_files_only=True);enc=lambda s:tok.encode(s,add_special_tokens=False)
    def kt(s):
        ids=enc(s);assert len(ids)==1,(s,ids);return ids[0]
    letters=[[kt(c),kt(' '+c)] for c in LETTERS]
    assert len(set(sum(letters,[])))==20
    items,ex=plan();dem=enc('\nExamples:\n'+'\n\n'.join(question(z)+'\nCorrect choice: '+LETTERS[int(z['answer'])] for z in ex))
    prompthead=enc('Here are examples of multiple-choice questions followed by the current question.\n')
    delim=enc('\nFinal answer:');rows=[];budget=56;engine=m.llm_engine
    source={} if mode=='native' else {(r['suite'],r['id']):r for r in json.loads((R/'tasks_native.json').read_text())}
    for j,z in enumerate(items):
        b=16 if j%2==0 else 32;seed=274100+j*64
        ending=enc('\n\nEnd of examples.\nCurrent question:\n'+question(z)+'\nThink briefly through the choices before deciding.\nReasoning:\n')
        need=1568-len(prompthead)-len(ending);assert 0<=need<len(dem)
        pr=prompthead+dem[:need]+ending+enc('Let');p={'prompt_token_ids':pr}
        m.generate([p],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
        result=dict(suite=z['suite'],id=z['id'],group=z['group'],gold=int(z['answer']),b=b,budget=budget,prompt_sha=hashlib.sha256(str(pr).encode()).hexdigest())
        for regime in (['free'] if mode=='native' else ['free','matched']):
            bank=None if regime=='free' else source[(z['suite'],z['id'])]['generated'];rt.reset()
            ACTIVE.update(on=True,b=b,seed=seed,budget=budget,delimiter=delim,ids=letters,pos=[0]*b,nopt=len(z['options']),scores={},bank=bank)
            keys=[];words={};seen={};roots=None
            for i in range(b):
                k=uuid.uuid4().hex;keys.append(k);engine.add_request(k,p,SamplingParams(max_tokens=budget+len(delim)+1,ignore_eos=True,temperature=.8,top_p=.95,seed=seed+i))
            t=0
            while engine.has_unfinished_requests():
                for out in engine.step():
                    if out.outputs:seen[out.request_id]=len(out.outputs[0].token_ids)
                    if out.finished:words[out.request_id]=list(out.outputs[0].token_ids)
                if len(seen)==b and t==0:
                    assert min(seen.values())==max(seen.values())==1
                    t=1
                elif t>0:
                    t+=1
                    if mode.startswith(('pause_','repeat_')):
                        actual=t-1
                        if (mode.startswith('pause_') and actual==32) or (mode.startswith('repeat_') and actual>0 and actual%8==0):
                            rt.compress(b)
                    elif t==4 and mode not in ('native','native16','native_repeat'):
                        roots=rt.validate(b,full=True)
                        assert roots[2]<.001,(z['id'],roots)
            ACTIVE['on']=False
            assert set(ACTIVE['scores'])==set(range(b)) and min(ACTIVE['pos'])==max(ACTIVE['pos'])==budget+len(delim)+1
            gens=[words[k][:budget] for k in keys]
            if bank is not None:assert gens==bank
            ordered=[ACTIVE['scores'][i] for i in range(b)];choices=[max(range(len(a)),key=a.__getitem__) for a in ordered]
            result[regime]=dict(scores=ordered,choices=choices,root_check=roots)
            if mode=='native':result['generated']=gens
        rows.append(result);path.with_suffix('.partial').write_text(json.dumps(rows))
        print(mode,j,z['suite'],z['id'],b,sum(a==result['gold'] for a in result['free']['choices']),flush=True)
    path.with_suffix('.partial').replace(path)
if __name__=='__main__':main(sys.argv[1])
