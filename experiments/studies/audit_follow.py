"""Verify restored outputs after erasing the device archive and all live PACE slots."""
from study_rd import *

@torch.inference_mode()
def audit(st,dev,tags):
    from breadth_trial import prompts
    st.prompts.update(prompts([dev]));bank=st.source(dev)
    st.start(dev['index'],'pace',82,bank['paths'])
    for n in range(1,82):st.step('pace',n)
    arc=st.arc;p=arc.P;p.check_tick(81);ls=st.obs.current(32);arc.setup_at(st.aux,st.obs,ls,81)
    original=p.big.clone();side=arc.side;side.move(False);private=side.raw.clone();stamp()
    result={}
    for tag in tags:
        if tag not in arc.blobs:continue
        conf=arc.blobs[tag];p.big.copy_(original);side.raw.copy_(private);side.move(True);stamp()
        size=arc.save(tag,ls);stamp();arc.gpu.fill_(213)
        arc.packed.wipe(ls,side,32,0);side.move(True);stamp()
        arc.restore(tag,ls,32,0,0);stamp();side.move(False);assert torch.equal(side.raw,private)
        assert size==conf['zs'][-1]+side.raw.numel()+p.tail_width*32*48
        errs=[]
        for l in (0,19,47):
            v=p.layout.views(original[:,l]);q=v['S'][1:].int()
            x=((torch.stack((q&15,q>>4),-1).flatten(-2).float()-8)*v['SC'][1:].float().repeat_interleave(64,-1)).transpose(0,1)
            out=base_state(p,l);hset=[0,17,37]
            if tag.startswith('dsq'):ref=rq(dsq(x[hset],int(tag[-1])))
            elif tag.startswith('z'):
                root=ls[l]['root'][hset].float()[:,None] if conf['root'] else 0
                z=(x[hset]-root).contiguous();raw=torch.zeros(round(z.numel()*conf['rate']/8)+64,device='cuda',dtype=torch.uint8)[:-64]
                transform(z,raw,conf['rate'],3,False);ref=torch.empty_like(z);transform(ref,raw,conf['rate'],3,True);ref=rq(ref+root)
            else:
                bit=conf['bits'][l]
                hset=sorted({int((bit==i).nonzero()[0].item()) for i in torch.unique(bit).tolist()})
                x=x[hset];r=ls[l]['root'][hset].float()[:,None]
                if tag.startswith('root4'):
                    r=rq(r)
                elif tag!='triple6':
                    g=(r.abs().amax(-1,keepdim=True)/127).half().float().clamp_min(2**-24)
                    r=(r/g).round().clamp(-127,127)*g
                y=x-r
                if tag in ('mixtrim','trim8','triplemix'):lo=y.topk(2,dim=1,largest=False).values[:,1];hi=y.topk(2,dim=1).values[:,1]
                else:lo=y.amin(1);hi=y.amax(1)
                m=power((hi+lo)*.5)[:,None];w=power((hi-lo)/3).clamp_min(2**-24)[:,None]
                ref=torch.zeros_like(y)
                for i,h in enumerate(hset):
                    b=int(bit[h]);lev=(1<<b)-1
                    if b:
                        step=w[i]*(3./lev);ref[i]=rq(r[i]+m[i]+(((y[i]-m[i])/step+lev*.5).round().clamp(0,lev)-lev*.5)*step)
                    else:assert torch.count_nonzero(p.layout.read(p.pool[l,32]['v'],torch.arange(1,33,device='cuda'))[:,h])==0
            err=float((out[hset]-ref).norm()/ref.norm().clamp_min(1e-9));assert err<.02,(tag,l,err)
            errs.append(err)
        result[tag]=dict(raw_bytes=size,private_byte_exact=True,relative_diff_against_reference=errs,checked_layers=[0,19,47]);print('PACKET_OK',tag,errs,flush=True)
    p.big.copy_(original);side.raw.copy_(private);side.move(True);st.step('pace',82);st.end()
    writejson(R/'follow_audit.json',result)
