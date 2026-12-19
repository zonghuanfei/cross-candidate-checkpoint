"""Full model; measure only quality. The CPU codec is the same validated binary reference as the pilot."""
import math,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,torch
import full_axis as study
from score_snapshots import unpack_base,make_packet,from_packet,pack_base,ss
pool=ThreadPoolExecutor(max_workers=4)
def one_head(c,s,r,axis):
    x=unpack_base(c,s)
    pkt=make_packet(x,r,axis)
    n=sum(a.nbytes for a in pkt)
    assert n==196608
    y=from_packet(pkt,r,axis)
    out,sc=pack_base(y)
    z=unpack_base(out,sc)
    return out,sc,ss(y-x),ss(z-x),ss(x),n
def convert(st,layers,axis):
    pre=post=den=0.;n=0;t=time.monotonic()
    for l,layer in enumerate(layers):
        v=st.ctrl.pace.pool[l,32]['v'];cs=v['S'][1:];sc=v['SC'][1:]
        assert cs.shape==(32,48,128,64)
        c=cs.transpose(0,1).contiguous().cpu().numpy()
        s=sc.transpose(0,1).contiguous().cpu().numpy()
        root=layer['root'].float().cpu().numpy()
        def work(h):return one_head(c[h],s[h],root[h],axis)
        for h,(oc,os,e1,e2,base,total) in enumerate(pool.map(work,range(48))):
            c[h]=oc;s[h]=os;pre+=e1;post+=e2;den+=base;n+=total
        cs.copy_(torch.from_numpy(c).transpose(0,1));sc.copy_(torch.from_numpy(s).transpose(0,1))
    assert n==48*48*196608 and all(math.isfinite(v) for v in (pre,post,den))
    print('AXIS_REFERENCE',axis,round(time.monotonic()-t,1),'s',flush=True)
    return dict(before=math.sqrt(pre/den),after=math.sqrt(post/den),base_archive_bytes=n)
study.change_axis=convert
if __name__=='__main__':
    try:study.main()
    finally:pool.shutdown()
