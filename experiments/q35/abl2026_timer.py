"""Symmetric two-dimensional DMA for selected branches. Shared headers need no CPU repacking."""
from abl2026_codec import Dense,FactorCheckpoint,N
import torch,ctypes,ctypes.util,time,random,statistics
lib=ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.12')
copy2=lib.cudaMemcpy2DAsync
copy2.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_int,ctypes.c_void_p]
copy2.restype=ctypes.c_int
def direct(dst,src,offset_from,offset_to,width):
    e=copy2(dst.data_ptr()+offset_to,dst.stride(0),src.data_ptr()+offset_from,src.stride(0),width,src.shape[0],1,torch.cuda.current_stream().cuda_stream)
    if e:raise RuntimeError(('cudaMemcpy2DAsync',e))
def stamp():
    torch.cuda.synchronize();return time.perf_counter()
def measure(layers,b,j):
    truth=[s['state'].index_select(0,s['saved'][:b].long()) for s in layers]
    tags=['dense','factorpower2'];L=len(layers);permidx=(j*7+3)%b
    ids=[s['saved'][:b].contiguous() for s in layers];individual=[i[permidx:permidx+1] for i in ids]
    owners=torch.arange(b,dtype=torch.int32,device='cuda');one=owners[:1]
    things={}
    for tag in tags:
        cls=Dense if tag=='dense' else FactorCheckpoint
        big=cls(b,tag,L); small=cls(1,tag,L);host=torch.empty_like(big.raw,device='cpu',pin_memory=True)
        things[tag]=(big,small,host)
    results=[]
    for rep in range(8):
        configs=[(tag,keep) for tag in tags for keep in [1,b]]
        random.Random(82411+j*61+b+rep).shuffle(configs)
        for tag,keep in configs:
            big,small,host=things[tag]
            for s,i,x in zip(layers,ids,truth):s['state'].index_copy_(0,i.long(),x)
            t0=stamp()
            for l,(s,i) in enumerate(zip(layers,ids)):big.encode(l,s['state'],i,s['root'])
            t1=stamp();host.copy_(big.raw,non_blocking=True);t2=stamp()
            if rep==0:
                big.raw.zero_();small.raw.zero_()
                for s,i in zip(layers,ids):s['state'].index_fill_(0,i.long(),0.)
            a=stamp()
            if keep==b:
                big.raw.copy_(host,non_blocking=True);dst=big;ix=ids;who=owners
            else:
                codes=N//4
                direct(small.raw,host,permidx*codes,0,codes)
                direct(small.raw,host,b*codes,codes,big.bytes-b*codes)
                dst=small;ix=individual;who=one
            t3=stamp()
            for l,(s,i) in enumerate(zip(layers,ix)):dst.restore(l,s['state'],who,i,s['root'])
            t4=stamp()
            if rep==0:
                if keep==1:
                    big.raw.copy_(host,non_blocking=True)
                    selected=owners[permidx:permidx+1]
                    for l,(s,i) in enumerate(zip(layers,ix)):
                        x=s['state'].index_select(0,i.long())
                        big.restore(l,s['state'],selected,i,s['root'])
                        assert torch.equal(x,s['state'].index_select(0,i.long()))
                else:
                    assert all(torch.isfinite(s['state'].index_select(0,i[:1].long())).all() for s,i in zip(layers,ids))
            else:
                results.append(dict(tag=tag,rep=rep,keep=keep,saved_bytes=host.numel(),loaded_bytes=dst.raw.numel(),pack_ms=1000*(t1-t0),save_ms=1000*(t2-t0),restore_ms=1000*(t4-a),dma_back_ms=1000*(t3-a),roundtrip_ms=1000*((t2-t0)+(t4-a))))
    for s,i,x in zip(layers,ids,truth):s['state'].index_copy_(0,i.long(),x)
    return dict(doc=j,b=b,layer_count=L,rows=results)
