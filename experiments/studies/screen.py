"""Six real development snapshots. Compare folded-state relative L2 after returning to PACE-4."""
import json
from pathlib import Path
import numpy as np
import torch
from zdev import transform
R=Path(__file__).resolve().parent
f16=lambda x:x.to(torch.float16).float()

def rq(x):
    t=x.reshape(*x.shape[:-1],2,64)
    sc=f16(t.abs().amax(-1,keepdim=True).clamp_min(1e-8)/7).clamp_min(2**-24)
    return (torch.round(t/sc).clamp(-7,7)*sc).reshape_as(x)

def power(x,n=2):
    a=x.clone();out=torch.zeros_like(x)
    for i in range(n):
        idx=(a*a).sum(-1).argmax(-1)
        v=a[torch.arange(len(a),device=x.device),idx]
        u=(a*v[:,None]).sum(-1);v=(a*u[:,:,None]).sum(-2)
        v=v/torch.linalg.vector_norm(v,dim=-1,keepdim=True).clamp_min(1e-14)
        u=(a*v[:,None]).sum(-1)
        out+=f16(u)[:,:,None]*f16(v)[:,None];a-=u[:,:,None]*v[:,None]
    return out

def cross(x,root,kind):
    # Shapes H B V K. Header estimators use only the candidate batch.
    rr=root
    if 'anchor8' in kind:
        g=f16(rr.abs().amax(-1,keepdim=True)/127).clamp_min(2**-24)
        rr=(rr/g).round().clamp(-127,127)*g
    alpha=torch.ones_like(rr[:,:,:1])
    if 'beta' in kind:
        alpha=f16((x.mean(1)*rr).sum(-1,keepdim=True)/rr.square().sum(-1,keepdim=True).clamp_min(1e-20)).clamp(0,1.5)
    rr=rr*alpha;delta=x-rr[:,None]
    lo=delta.amin(1);hi=delta.amax(1)
    mid=(hi+lo)*.5;step=(hi-lo)/3.
    if 'rms' in kind:
        mid=delta.mean(1);step=delta.std(1,unbiased=False)*1.06
    if 'trim' in kind:
        low=delta.topk(2,dim=1,largest=False).values[:,1];high=delta.topk(2,dim=1).values[:,1]
        mid=(high+low)*.5;step=(high-low)/3
    if 'group' in kind:
        m=f16(mid.view(len(x),128,4,32).mean(-1)).repeat_interleave(32,-1)
        w=f16(step.view(len(x),128,4,32).square().mean(-1).sqrt()).repeat_interleave(32,-1)
    else:
        m=power(mid,1 if 'rank1' in kind else 2);w=power(step,1 if 'rank1' in kind else 2)
    w=w.clamp_min(2**-24)
    def quant(levels):
        interval=w*(3/levels)
        code=((delta-m[:,None])/interval[:,None]+levels*.5).round().clamp(0,levels)
        return rr[:,None]+m[:,None]+(code-levels*.5)*interval[:,None]
    approx=quant(3)
    if 'mix' in kind:
        opts=[quant(v) for v in (1,7)]
        # Use distortion gain per extra bit with exactly as many promotions as demotions.
        e=lambda y:(y-x).square().sum((1,2,3));base=e(approx)
        cheap=(e(opts[0])-base);benefit=(base-e(opts[1]))
        order=cheap.argsort();low=order[:len(x)//8]
        benefit[low]=-torch.inf;high=benefit.argsort(descending=True)[:len(low)]
        approx[low]=opts[0][low];approx[high]=opts[1][high]
    if 'escape' in kind:
        residual=(x-approx).view(len(x),32,-1,64)
        # One signed FP16 residual and a one-byte position in every 64-value block, per candidate.
        ix=residual.abs().argmax(-1,keepdim=True)
        err=residual.gather(-1,ix);approx=approx.clone();approx.view_as(residual).scatter_add_(-1,ix,f16(err))
    return approx

def dsq(x,bits):
    ch=f16(x.abs().mean(-1,keepdim=True).sqrt()).clamp_min(2**-24)
    key=f16((x.abs()/ch).amax(-2,keepdim=True)).clamp_min(2**-24)
    q=2**(bits-1)-1
    return (x/(ch*key).clamp_min(1.e-12)*q).round().clamp(-q,q)*(ch*key)/q

@torch.inference_mode()
def main():
    out=[];horiz=torch.tensor(json.loads((R/'dasc_masks.json').read_text())['horizons'])
    kinds=['stable','beta','beta_anchor8','beta_anchor8_rank1','beta_anchor8_trim','beta_anchor8_rms','beta_anchor8_group','beta_anchor8_rms_group','beta_anchor8_mix','beta_anchor8_escape','anchor8','triple6','triple12','triple25']
    assert len(list((R/'snapshots').glob('*.npz')))==6
    for f in sorted((R/'snapshots').glob('*.npz')):
        a=np.load(f);t=lambda k:torch.as_tensor(a[k],device='cuda')
        s=t('S').int();x=(torch.stack((s&15,s>>4),-1).flatten(-2).float()-8)*t('SC').float().repeat_interleave(64,-1)
        root=t('root');hv=t('horizon');den=x.square().sum()
        def log(tag,y,bpv,rt):
            diff=rq(y)-x
            out.append(dict(snapshot=f.stem,tag=tag,error=float((diff.square().sum()/den).sqrt()),bits_per_base_value=bpv,root_mib=rt))
        for kind in kinds:
            trial=cross(x,root,'stable' if kind.startswith('triple') else kind)
            anchor=36.5625 if 'anchor8' in kind else 72.
            bits=2.03125+(0.00390625 if 'beta' in kind else 0)
            if 'rank1' in kind:bits-=.015625
            if 'mix' in kind:bits+=8/(32*16384)
            if 'escape' in kind:bits+=24/64
            if kind.startswith('triple'):
                frac={'triple6':1/16,'triple12':1/8,'triple25':1/4}[kind]
                cut=horiz.flatten().sort().values[int(frac*horiz.numel())-1]
                trial[hv<=cut]=0.;bits*=1-frac
            log(kind,trial,bits,anchor)
        for bits in (2,3,4):
            for residual in (False,True):
                z=x-root[:,None] if residual else x
                log(f'dsq{bits}'+('_res' if residual else ''),dsq(z,bits)+(root[:,None] if residual else 0),bits+.25,72 if residual else 0)
        for rate in (2.,2.5,4.):
            for dims in (2,3):
                for residual in (False,True):
                    z=(x-root[:,None] if residual else x).contiguous()
                    raw=torch.zeros(round(z.numel()*rate/8)+64,dtype=torch.uint8,device='cuda')[:-64]
                    transform(z,raw,rate,dims,False);y=torch.empty_like(z);transform(y,raw,rate,dims,True)
                    log(f'zfp{rate}_{dims}d'+('_res' if residual else ''),y+(root[:,None] if residual else 0),rate,72 if residual else 0)
        (R/'screen.json').write_text(json.dumps(out))
        print('SNAPSHOT_DONE',f.stem,flush=True)
    print('SCREEN_DONE',len(out),flush=True)
if __name__=='__main__':main()
