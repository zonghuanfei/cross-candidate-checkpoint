"""Alternative to offload: retain the reusable prefix and rebuild just the real generated suffix."""
from vllm import SamplingParams
import torch,time,statistics
def compare(llm,pr,history,N,b):
    rows=[]
    for length in (16,80):
        for count in (1,b//4,b):
            idx=[i*(b//count) for i in range(count)]
            prompts=[{'prompt_token_ids':pr+s[:length]} for s in (history[i] for i in idx)]
            times=[];cached=[]
            for rep in range(4):
                torch.cuda.synchronize();tic=time.perf_counter()
                outs=llm.generate(prompts,SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
                torch.cuda.synchronize();elapsed=(time.perf_counter()-tic)*1000
                assert len(outs)==count and all(len(o.outputs[0].token_ids)==1 for o in outs)
                cached=[int(o.num_cached_tokens) for o in outs]
                if rep:times.append(elapsed)
            rows.append(dict(t=length,keep=count,ms=times,median=statistics.median(times),cached_min=min(cached),cached_max=max(cached),prompt_tokens=len(pr),N=N))
    return rows
