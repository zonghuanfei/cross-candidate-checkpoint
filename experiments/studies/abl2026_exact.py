"""Restore bit-identical 27B snapshots for all arms, then score eight real next words on identical histories."""
from abl2026_base import *
from abl2026_codec import Dense,FactorCheckpoint,mixed_round,row_round,N
from other_state import Other
from live_trip import Extra
import numpy as np
SCR=R/'abl2026_scratch'
def play(model,obs,q,j,record,apply):
    seed=324227+j*64;bank=record['bank'];ids=[];seen={};e=model.llm_engine
    T.update(active=True,seed=seed,bank=[v[79:] for v in bank],cursor=[0]*B,top=[[] for _ in range(B)],score_after=2)
    obs.reset()
    for i in range(B):
        key=uuid.uuid4().hex;ids.append(key)
        e.add_request(key,{'prompt_token_ids':q+bank[i][:79]},SamplingParams(max_tokens=10,temperature=.85,top_p=.95,ignore_eos=True,seed=seed+i))
    while len(seen)<B:
        for z in e.step():
            if z.outputs:seen[z.request_id]=len(z.outputs[0].token_ids)
    assert set(seen.values())=={1},seen
    oo=e.step();assert len(oo)==B and all(len(z.outputs[0].token_ids)==2 for z in oo)
    metrics=apply(obs.current(B))
    for k in range(3,11):
        oo=e.step();assert len(oo)==B and all(len(z.outputs[0].token_ids)==k for z in oo)
    ans={z.request_id:list(z.outputs[0].token_ids) for z in oo}
    assert not e.has_unfinished_requests() and all(ans[r]==bank[i][79:] for i,r in enumerate(ids)) and all(len(v)==8 for v in T['top'])
    T['active']=False;return T['top'],metrics
@torch.inference_mode()
def main():
    native=json.loads((R/'abl2026_native.json').read_text());fixed=json.loads((R/'abl2026_frozen.json').read_text());assert len(fixed)==B
    aux=Other();model,obs,prompts=engine()
    factors=torch.load(R/'abl2026_frozen_factors.pt',weights_only=True).cuda()
    dense=Dense(B,'dense',48);rank=FactorCheckpoint(B,'factorpower2',48)
    owners=torch.arange(B,dtype=torch.int32,device='cuda')
    target=R/'abl2026_exact_results.json';rows=json.loads(target.read_text()) if target.exists() else []
    for j,(p,native_q,rec) in enumerate(zip(prompts,native,fixed)):
        tags=['native','row','dense','rank','mixed','noroot']
        if all(any(x['j']==j and x['tag']==t for x in rows) for t in tags):continue
        assert rec['sha']==p['sha']==native_q['sha']
        raw=np.memmap(SCR/f'raw_{j:02d}.bin',mode='c',dtype='<f4',shape=(48,B,48,128,128))
        state=torch.from_numpy(raw).to('cuda'); del raw
        roots=torch.load(SCR/f'root_{j:02d}.pt',weights_only=True).cuda()
        side=torch.load(SCR/f'side_{j:02d}.pt',weights_only=True);sideload=side['raw'].cuda()
        fp_expected=torch.tensor(rec['meta']['fp'])
        # Literal file fingerprints guarantee layer and slot ordering before any codec sees the tensor.
        sample=state[::6].reshape(8,B,-1)[:,:,::32749].transpose(0,1).reshape(B,-1).cpu()
        assert torch.equal(fp_expected,sample)
        fm=rec['meta'];assert sorted(fm['canonical'])==sorted(fm['row_owner'])==list(range(B))
        frozen_slot={v:i for i,v in enumerate(fm['canonical'])}; frozen_row={v:i for i,v in enumerate(fm['row_owner'])}
        private=permutation(j).argsort().cuda()
        model.generate([{'prompt_token_ids':p['tokens']}],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
        random.Random(741+j).shuffle(tags)
        for tag in tags:
            if any(x['j']==j and x['tag']==tag for x in rows):continue
            def inject(layers):
                mapping=layers[0]['mapping'];assert all(torch.equal(s['mapping'],mapping) for s in layers)
                rr=[T['row_owner'][i] for i in range(B)];canonical=[None]*B
                for r,i in enumerate(mapping.cpu().tolist()):canonical[i]=rr[r]
                ic=torch.tensor([frozen_slot[x] for x in canonical],device='cuda')
                ir=torch.tensor([frozen_row[x] for x in rr],device='cuda')
                groups=private[ic].to(torch.int32);extra=Extra(aux,obs,B,3136)
                assert [v[2] for v in extra.entries]==side['shapes'] and extra.count==side['count']
                for kind,z,n,obj,idx in extra.entries:
                    src=sideload[z:z+n].view(B,-1);dst=extra.raw[z:z+n].view(B,-1)
                    torch.index_select(src,0,ic if kind=='conv' else ir,out=dst)
                extra.move(True)
                err=torch.zeros((),dtype=torch.float64,device='cuda');den=torch.zeros_like(err)
                zero=torch.zeros_like(roots[0])
                for l,s in enumerate(layers):
                    ix=s['saved'];ss=s['state'];real=state[l].index_select(0,ic);root=roots[l]
                    ss.index_copy_(0,ix.long(),real)
                    if tag=='row':row_round(ss,ix,root)
                    elif tag in ('dense','rank','noroot'):
                        codec=dense if tag=='dense' else rank;par=zero if tag=='noroot' else root
                        codec.encode(l,ss,ix,par);codec.restore(l,ss,owners,ix,par)
                    elif tag=='mixed':mixed_round[(N//512,B)](ss,ix,root,factors[l],groups,ss.stride(0),num_warps=4)
                    err+=(ss.index_select(0,ix.long())-real).square().sum().double();den+=real.square().sum().double()
                return float((err/den).sqrt())
            pred,error=play(model,obs,p['tokens'],j,native_q,inject)
            exact=sum(y==t for a,b in zip(pred,rec['top']) for y,t in zip(a,b))
            rows.append(dict(j=j,id=p['id'],suite=p['suite'],sha=p['sha'],tag=tag,state_error=error,pred=pred,positions=256,against_recorded=exact/256))
            writejson(target,rows);print('paired',j+1,tag,round(error,4),round(exact/256,4),flush=True)
        del state,sideload,roots;torch.cuda.synchronize()
    assert len(rows)==192;print('ALL_PAIRED_DONE',flush=True)
if __name__=='__main__':main()
