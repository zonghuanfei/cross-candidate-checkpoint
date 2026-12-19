"""One exact FP32 snapshot per question on scratch; mixed extrema derived from these very same bytes."""
from abl2026_base import *
from factor_checkpoint import factorize
from other_state import Other
from live_trip import Extra
import shutil,numpy as np,time
SCR=R/'abl2026_scratch'
@torch.inference_mode()
def main():
    SCR.mkdir(exist_ok=True)
    if shutil.disk_usage(SCR).free<230*2**30:raise RuntimeError('reserve for shared disk')
    aux=Other();model,obs,prompts=engine()
    native=json.loads((R/'abl2026_native.json').read_text());records=[]
    lo=torch.empty((48,B,48,128,128));hi=torch.empty_like(lo)
    for j,p in enumerate(prompts):
        file=SCR/f'raw_{j:02d}.bin';rootfile=SCR/f'root_{j:02d}.pt';side=SCR/f'side_{j:02d}.pt'
        perm=permutation(j).cuda()
        def capture(layers):
            arr=np.memmap(file,mode='w+',dtype='<f4',shape=(48,B,48,128,128))
            roots=[];fp=fingerprint(layers)
            for l,s in enumerate(layers):
                state=s['state'].index_select(0,s['saved'].long())
                cpu=state.cpu();arr[l]=cpu.numpy();roots.append(s['root'].cpu())
                d=(state-s['root'].float()).index_select(0,perm)
                if j==0:lo[l].copy_(d);hi[l].copy_(d)
                else:
                    a=lo[l].cuda();b=hi[l].cuda()
                    lo[l].copy_(torch.minimum(a,d));hi[l].copy_(torch.maximum(b,d))
            del arr
            ex=Extra(aux,obs,B,3136);ex.move(False)
            torch.save(dict(raw=ex.raw.cpu(),count=ex.count,shapes=[n for t,z,n,obj,idx in ex.entries]),side)
            torch.save(torch.stack(roots),rootfile)
            mapping=layers[0]['mapping'].cpu().tolist()
            assert sorted(mapping)==list(range(B)) and sorted(T['row_owner'])==list(range(B))
            assert all(torch.equal(s['mapping'],layers[0]['mapping']) for s in layers)
            canonical=[None]*B
            row_owner=[T['row_owner'][i] for i in range(B)]
            for row,idx in enumerate(mapping):canonical[idx]=row_owner[row]
            return dict(fp=fp.tolist(),canonical=canonical,row_owner=row_owner)
        # Record the exact states in a pass with the known, fixed native token histories.
        words,pred,fp=run(model,obs,j,p,capture,native[j]['bank'])
        records.append(dict(j=j,id=p['id'],sha=p['sha'],meta=fp,top=pred))
        writejson(R/'abl2026_frozen.json',records)
        print('freeze exact',j+1,'disk_free_GiB',shutil.disk_usage(SCR).free//2**30,flush=True)
    fac=torch.empty((48,B,49152),dtype=torch.float16,device='cpu')
    for l in range(48):
        a=lo[l].cuda();b=hi[l].cuda()
        for g in range(B):
            tmp=torch.stack(((a[g]+b[g])*.5,(b[g]-a[g])/3.))
            f=torch.empty(49152,device='cuda',dtype=torch.float16)
            factorize[(96,)](tmp,f,2,True,num_warps=8);fac[l,g].copy_(f)
    torch.save(fac,R/'abl2026_frozen_factors.pt')
    print('FREEZE_DONE',flush=True)
if __name__=='__main__':main()
