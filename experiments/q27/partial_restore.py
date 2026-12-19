"""Time a cold, selective resume. A shared header must also come back over PCIe."""
import torch,time,statistics
from checkpoint_gpu import Checkpoint
def measured(snap,host,layers,truth):
    b=snap.b;L=len(layers);result=[]
    if b<4:return result
    def views(raw,layout):
        out=[];off=0
        for x in layout.fields:
            n=x.shape[-1]*x.element_size();out.append(raw[:,off:off+n].view(x.dtype));off+=n
        return out
    cold=views(host,snap)
    for count in (1,b//4):
        owners=torch.arange(count,dtype=torch.long)*(b//count)
        dst=type(snap)(count,snap.tag,L);compact=torch.empty_like(dst.raw,device='cpu',pin_memory=True);parts=views(compact,dst)
        packed_ids=torch.arange(count,dtype=torch.int32,device='cuda');ownerdev=owners.cuda()
        saved=[l['saved'][ownerdev].contiguous() for l in layers]
        ref=[l['state'].index_select(0,ix.long()) for l,ix in zip(layers,saved)]
        def gather():
            for j,(source,target) in enumerate(zip(cold,parts)):
                if snap.join and j>0:target.copy_(source)
                else:
                    width=source.shape[-1]//b
                    torch.index_select(source.reshape(L,b,width),1,owners,out=target.reshape(L,count,width))
        times=[]
        for r in range(4):
            torch.cuda.synchronize();z=time.perf_counter();gather();packed=time.perf_counter()
            dst.raw.copy_(compact,non_blocking=True);torch.cuda.synchronize();on_device=time.perf_counter()
            for i,layer in enumerate(layers):dst.restore(i,layer['state'],packed_ids,saved[i],layer['root'])
            torch.cuda.synchronize();done=time.perf_counter()
            if r:times.append([(packed-z)*1000,(on_device-packed)*1000,(done-on_device)*1000,(done-z)*1000])
        # The compact cold gather must produce exactly the same bytes numerically as complete restore.
        assert all(torch.equal(original,layer['state'].index_select(0,idx.long())) for original,layer,idx in zip(ref,layers,saved))
        result.append(dict(keep=count,bytes=compact.numel(),ms=times,median=[statistics.median(a[i] for a in times) for i in range(4)]))
        del dst,compact,parts,ref
    return result
