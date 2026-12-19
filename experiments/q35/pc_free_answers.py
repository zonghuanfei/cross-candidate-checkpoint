"""Official answer-label readout after identical branch prefixes; final-token logits stay unmodified for scoring."""
import torch
from transformers import AutoTokenizer
from vllm.v1.sample.sampler import Sampler
from shock_tasks import plan
from wide_engine import T,B
class AnswerReadout:
    def __init__(self):
        self.current=None
        tok=AutoTokenizer.from_pretrained('/model',local_files_only=True)
        enc=lambda x:tok.encode(x,add_special_tokens=False)
        self.delim=enc('\nFinal answer:')
        self.letters=[]
        for c in 'ABCDEFGHIJ':
            vals=[enc(c),enc(' '+c)];assert all(len(v)==1 for v in vals)
            self.letters.append([v[0] for v in vals])
        items,_=plan();self.items={(v['suite'],v['id']):v for v in items}
        old=Sampler.forward
        def capture(sampler,logits,sampling_metadata,*a,**kw):
            if self.current is not None and T.get('active'):
                ids=[(r,int(g.initial_seed())-T['seed']) for r,g in sampling_metadata.generators.items()]
                edits=[(r,self.delim[T['cursor'][o]-self.start_delimiter]) for r,o in ids if 0<=o<B and self.start_delimiter<=T['cursor'][o]<self.pos]
                if edits:
                    logits=logits.clone()
                    rows,tokens=zip(*edits)
                    logits[list(rows)]=-float('inf')
                    logits[list(rows),list(tokens)]=0.
                pairs=[(r,o) for r,o in ids if 0<=o<B and T['cursor'][o]==self.pos]
                if pairs:
                    choice=logits[[r for r,_ in pairs]][:,self.flat].float().reshape(len(pairs),-1,2).logsumexp(-1).argmax(-1).cpu().tolist()
                    for (_,o),v in zip(pairs,choice):self.current[o]=v
            return old(sampler,logits,sampling_metadata,*a,**kw)
        Sampler.forward=capture
    def start(self,question,end):
        item=self.items[(question['suite'],question['id'])]
        self.flat=[v for pair in self.letters[:len(item['options'])] for v in pair]
        self.start_delimiter=end
        self.pos=end+len(self.delim);self.gold=int(item['answer']);self.current={}
    def finish(self,keep):
        assert len(self.current)==keep
        out=dict(gold=self.gold,pred=[self.current[k] for k in sorted(self.current)])
        self.current=None
        return out
