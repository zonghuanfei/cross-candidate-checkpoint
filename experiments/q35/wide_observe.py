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
        if b!=int(__import__('os').environ['WIDE_B']):return native(**kw)
        al=kw['A_log'];ids=kw['ssm_state_indices'];state=kw['initial_state'];key=(al.data_ptr(),b);dev=al.device
        if key not in self.layers:
            self.layers[key]=dict(time=torch.full((1,),-1,device=dev,dtype=torch.int32),bad=torch.zeros(1,device=dev,dtype=torch.int32),saved=torch.empty(b,device=dev,dtype=torch.int32),mapping=torch.empty(b,device=dev,dtype=torch.int32),root=torch.empty(32,128,128,device=dev,dtype=torch.bfloat16),state=state)
        assert tuple(state.shape[1:])==(32,128,128) and state[0].is_contiguous(),state.shape
        s=self.layers[key];reorder[(1,)](ids,s['saved'],s['time'],s['mapping'],s['bad'],b,2**29,num_warps=4)
        seed[(32,16)](state,ids,s['root'],s['time'],state.stride(0),num_warps=4)
        return native(**kw)
    def current(self,b):
        layers=[s for (k,n),s in self.layers.items() if n==b];assert len(layers)==30
        assert len({int(s['time']) for s in layers})==1 and all(int(s['bad'])==0 for s in layers)
        assert all(int(s['saved'].min())>0 and len(s['saved'].unique())==b for s in layers)
        return layers
