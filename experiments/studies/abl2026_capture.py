from abl2026_base import *
from factor_checkpoint import factorize
import time
@torch.inference_mode()
def main():
    model,obs,prompts=engine()
    shape=(48,B,48,128,128)
    lo=torch.empty(shape,device='cpu');hi=torch.empty_like(lo)
    data=[]
    for j,p in enumerate(prompts):
        perm=permutation(j).cuda()
        def capture(layers):
            fp=fingerprint(layers)
            numer=torch.zeros(2,device='cuda',dtype=torch.float64);den=torch.zeros_like(numer[0])
            for l,s in enumerate(layers):
                ids=s['saved'].long()[perm]
                state=s['state'].index_select(0,ids)
                root=s['root'].reshape(1,-1).float()
                d=state.reshape(B,-1)-root
                for i,t in enumerate([d.view(-1,B),d.t()]):
                    low,high=torch.aminmax(t,dim=1,keepdim=True)
                    mid=((low+high)*.5).half().float()
                    width=((high-low)/3).half().float().clamp_min(2**-24)
                    code=((t-mid)/width+1.5).round().clamp(0,3)
                    error=(code-1.5)*width+(mid-t)
                    numer[i]+=error.square().sum(dtype=torch.float32).double()
                den+=state.square().sum().double()
                residual=d.view_as(state)
                if j==0:
                    lo[l].copy_(residual);hi[l].copy_(residual)
                else:
                    a=lo[l].to('cuda');b=hi[l].to('cuda')
                    lo[l].copy_(torch.minimum(a,residual));hi[l].copy_(torch.maximum(b,residual))
            return fp.tolist(),(numer/den).sqrt().tolist()
        bank,top,stats=run(model,obs,j,p,capture)
        assert len(set(tuple(w) for w in bank))>=2 and len(top)==B and all(len(x)==END-PAUSE for x in top)
        data.append(dict(id=p['id'],suite=p['suite'],sha=p['sha'],bank=bank,top=top,fingerprint=stats[0],axis=stats[1],distinct=len(set(tuple(w) for w in bank))))
        writejson(R/'abl2026_native.json',data)
        print('capture',j+1,p['suite'],stats[1],flush=True)
    fac=torch.empty((48,B,2*48*2*256),dtype=torch.float16,device='cpu')
    for l in range(48):
        low=lo[l].cuda();high=hi[l].cuda()
        for g in range(B):
            tmp=torch.stack(((high[g]+low[g])*.5,(high[g]-low[g])/3.)).contiguous()
            f=torch.empty(fac.size(-1),device='cuda',dtype=torch.float16)
            factorize[(96,)](tmp,f,2,True,num_warps=8)
            fac[l,g].copy_(f)
    torch.save(fac,R/'abl2026_mixed_factors.pt')
    print('CAPTURE_COMPLETE',len(data),flush=True)
if __name__=='__main__':main()
