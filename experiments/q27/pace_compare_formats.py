"""Formats used at a single materialized checkpoint; vLLM stores values before keys."""
from pathlib import Path
import torch,sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'sq_source'/'src'))
from statequant.presets import pace48
from statequant.quantizer import Quantizer
from factor_checkpoint import headers,factorize,low_headers,N
import triton,triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def set_cross(S,I,P,F,STR:tl.constexpr,MAX:tl.constexpr):
    z=tl.program_id(0)*512+tl.arange(0,512);j=tl.program_id(1);ix=tl.load(I+j).to(tl.int64);p=tl.load(P+z).to(tl.float32)
    x=tl.load(S+ix*STR+z).to(tl.float32)
    m,w=low_headers(F,z,2);w=tl.maximum(w*(3./MAX),5.960464477539063e-8)
    q=tl.minimum(float(MAX),tl.maximum(0.,libdevice.rint((x-p-m)/w+MAX*.5)))
    tl.store(S+ix*STR+z,p+m+(q-MAX*.5)*w)
def cross4zero(s,ix,temp,f,zero):
    headers[(N//64,)](s,ix,zero,temp,s.stride(0),len(ix),num_warps=4)
    factorize[(96,)](temp,f,2,True,num_warps=8)
    set_cross[(N//512,len(ix))](s,ix,zero,f,s.stride(0),15,num_warps=4)
def candidates():
    out={}
    for axis in ('k','v'):
        for rot in [None,'hadamard']:
            for affine,g in [(False,32),(True,64),(True,128)]:
                key=f'{axis}-{rot}-{g}-{int(affine)}'
                out[key]=Quantizer(2,axis,g,affine=affine,zero_point='fp',rotation=rot,scale_dtype='fp16')
    return out
def standard4():
    return Quantizer(4,'k',64,scale_dtype='fp16')
def calibrate(model,obs,prompts,gates):
    from abl2026_base import run,B,T,plan,question,writejson
    from transformers import AutoTokenizer
    import random,hashlib
    tok=AutoTokenizer.from_pretrained('/model',local_files_only=True);enc=lambda x:tok.encode(x,add_special_tokens=False)
    items,examples=plan();old={(p['suite'],p['id']) for p in prompts}
    dev=[]
    for suite in ('ARC-Challenge','MMLU-Pro'):
        dev.extend([x for x in items if x['suite']==suite and (suite,x['id']) not in old][:2])
    assert len(dev)==4
    mix=pace48(paper=True);fmts=candidates();costs={k:[0.]*48 for k in fmts}
    for j,x in enumerate(dev):
        ex=examples.copy();random.Random(9918+j).shuffle(ex)
        tail=enc('\nQuestion: '+question(x)+'\nShow your reasoning.\n')
        demo=enc('Examples:\n'+'\n'.join(question(z)+'\nAnswer: '+chr(65+int(z['answer'])) for z in ex))
        p={'tokens':demo[:3136-len(tail)]+tail+enc('Let')}
        def observe(layers):
            rec=[v for (ptr,b),v in obs.layers.items() if b==B]
            keys=[ptr for ptr,b in obs.layers if b==B];assert len(rec)==48 and len(keys)==48
            for l,(s,ptr) in enumerate(zip(layers,keys)):
                ix=s['saved'][:8].long()
                real=s['state'].index_select(0,ix).transpose(-1,-2)
                decay=gates[ptr][:8].reshape(8,1,48)
                mix.observe(l,real,decay)
                energy=real.square().sum().clamp_min(1e-12)
                for k,fmt in fmts.items():costs[k][l]+=float((fmt.fake(real)-real).square().sum()/energy)
        T['score_after']=999
        run(model,obs,60+j,p,observe)
        print('calibration',j+1,flush=True)
    mix.finalize()
    chosen=[min(costs,key=lambda k:costs[k][l]) for l in range(48)]
    plan_out=dict(dev=[(x['suite'],x['id']) for x in dev],costs=costs,chosen=chosen,mask={str(l):v.tolist() for l,v in mix.masks.items()})
    writejson(R/'pace_compare_plan.json',plan_out)
    return plan_out
