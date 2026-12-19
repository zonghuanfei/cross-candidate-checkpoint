from abl2026_base import *
from abl2026_codec import Dense,FactorCheckpoint,mixed_round,row_round,N
from abl2026_timer import measure
import statistics,sys,time
@torch.inference_mode()
def main():
    base=json.loads((R/'abl2026_native.json').read_text());assert len(base)==B
    model,obs,prompts=engine()
    factors=torch.load(R/'abl2026_mixed_factors.pt',map_location='cpu',weights_only=True).cuda()
    assert factors.shape==(48,B,49152)
    tags=['native','row','dense','rank','mixed','noroot']
    dense=Dense(B,'dense',48);rank=FactorCheckpoint(B,'factorpower2',48)
    owners=torch.arange(B,dtype=torch.int32,device='cuda')
    nd=(R/'abl2026_results.json');rows=json.loads(nd.read_text()) if nd.exists() else []
    nt=R/'abl2026_times.json';timing=json.loads(nt.read_text()) if nt.exists() else []
    for j,(p,bank) in enumerate(zip(prompts,base)):
        assert p['sha']==bank['sha']
        expected=torch.tensor(bank['fingerprint']);private=permutation(j).argsort()
        methods=tags.copy();random.Random(123+37*j).shuffle(methods)
        saved=[];ancestors=[]
        for tag in methods:
            if any(x['j']==j and x['tag']==tag for x in rows):continue
            def action(layers):
                fp=fingerprint(layers)
                size=expected.norm(dim=1).clamp_min(1e-7);dist=(fp[:,None]-expected[None,:]).norm(dim=2)/size[None,:]
                from scipy.optimize import linear_sum_assignment
                # Identical trajectories can coincide. Break exact ties in canonical order.
                diagonal_distance=(torch.arange(B)[:,None]-torch.arange(B)[None,:]).abs().double()
                _,col=linear_sum_assignment((dist.double()+1e-13*diagonal_distance).numpy())
                mapping=torch.tensor(col,dtype=torch.long);minimum=dist[torch.arange(B),mapping]
                # Distinct trajectories must map to the same ordered original states for mixed-group membership.
                assert torch.equal(mapping.sort().values,torch.arange(B)) and minimum.max()<.015,(j,tag,minimum.max().item(),mapping.tolist())
                if not saved:
                    inverse=mapping.argsort().cuda()
                    for s in layers:
                        idx=s['saved'].long().index_select(0,inverse)
                        saved.append(s['state'].index_select(0,idx));ancestors.append(s['root'].clone())
                gpu_map=mapping.cuda()
                for l,s in enumerate(layers):
                    s['state'].index_copy_(0,s['saved'].long(),saved[l].index_select(0,gpu_map))
                    s['root'].copy_(ancestors[l])
                groups=private[mapping].to('cuda',torch.int32)
                sumerr=torch.zeros((),dtype=torch.float64,device='cuda');total=torch.zeros_like(sumerr)
                zeros=torch.zeros_like(layers[0]['root']) if tag=='noroot' else None
                for l,s in enumerate(layers):
                    ix=s['saved'];state=s['state'];root=s['root']
                    if tag=='row':row_round(state,ix,root)
                    elif tag in ('dense','rank','noroot'):
                        c=dense if tag=='dense' else rank;par=zeros if tag=='noroot' else root
                        c.encode(l,state,ix,par);c.restore(l,state,owners,ix,par)
                    elif tag=='mixed':
                        mixed_round[(N//512,B)](state,ix,root,factors[l],groups,state.stride(0),num_warps=4)
                    real=saved[l].index_select(0,gpu_map)
                    sumerr+=(state.index_select(0,ix.long())-real).square().sum().double()
                    total+=real.square().sum().double()
                val=float((sumerr/total).sqrt())
                if tag=='native' and j in (0,1,2,3):
                    for b in [16,32]:
                        if not any(x['doc']==j and x['b']==b for x in timing):
                            tm=measure(layers,b,j);timing.append(tm);writejson(nt,timing)
                            print('timing',j,b,flush=True)
                return val,minimum.max().item()
            _,pred,(err,drift)=run(model,obs,j,p,action,bank['bank'])
            top=bank['top'];same=sum(a==b for xx,yy in zip(pred,top) for a,b in zip(xx,yy))
            n=B*(END-PAUSE);assert all(len(x)==END-PAUSE for x in pred)
            record=dict(j=j,sha=p['sha'],suite=p['suite'],id=p['id'],tag=tag,state_error=err,agreement=same/n,match=same,positions=n,max_fingerprint_drift=drift,pred=pred)
            rows.append(record);writejson(nd,rows)
            print('eval',j+1,tag,round(err,4),round(same/n,4),round(drift,5),flush=True)
        del saved,ancestors
    assert len(rows)==len(tags)*B and len(timing)==8
    print('ALL_ABLATIONS_DONE',len(rows),len(timing),flush=True)
if __name__=='__main__':main()
