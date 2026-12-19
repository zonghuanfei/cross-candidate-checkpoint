"""Read-only placement diagnostics and a first-touch, registered pinned buffer for both contestants."""
import os,mmap,ctypes,ctypes.util,statistics,torch,random
import numpy as np
from pathlib import Path
def placement(t):
    addr=t.data_ptr();start=None
    for line in Path('/proc/self/maps').read_text().splitlines():
        lo,hi=[int(v,16) for v in line.split()[0].split('-')]
        if lo<=addr<hi:start=lo;break
    if start is None:return ''
    return next((s for s in Path('/proc/self/numa_maps').read_text().splitlines() if s.startswith(format(start,'x')+' ')),'')
class Registered:
    def __init__(self,n):
        self.n=n=(n+4095)//4096*4096
        self.mem=mmap.mmap(-1,n+8192,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS,prot=mmap.PROT_READ|mmap.PROT_WRITE)
        self.t=torch.frombuffer(self.mem,dtype=torch.uint8,count=n,offset=4096)
        libc=ctypes.CDLL(None);protect=libc.mprotect;protect.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int];protect.restype=ctypes.c_int
        for edge in [self.t.data_ptr()-4096,self.t.data_ptr()+n]:
            if protect(edge,4096,0):raise RuntimeError('mmap guard setup failed')
        self.t.numpy().fill(0)
        self.rt=ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.12')
        f=self.rt.cudaHostRegister;f.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint];f.restype=ctypes.c_int
        err=f(self.t.data_ptr(),n,0)
        if err:raise RuntimeError(('cudaHostRegister',err))
        assert self.t.is_pinned()
    def close(self):
        f=self.rt.cudaHostUnregister;f.argtypes=[ctypes.c_void_p];f.restype=ctypes.c_int
        err=f(self.t.data_ptr());assert err==0,err
def calibrate(ordinary,side):
    n=min(192*2**20,ordinary.numel())
    reg=None
    cpus=os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0,{32});reg=Registered(ordinary.numel()+side.numel())
    except (RuntimeError,OSError) as err:print('host registration unavailable',err,flush=True)
    finally:os.sched_setaffinity(0,cpus)
    cand={'torch':ordinary}
    if reg is not None:cand['registered']=reg.t
    dev=torch.zeros(n,dtype=torch.uint8,device='cuda');tm={nm:[] for nm in cand}
    for rep in range(7):
        names=list(cand);random.Random(4487+rep).shuffle(names)
        for name in names:
            h=cand[name][:n];a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);c=torch.cuda.Event(enable_timing=True)
            a.record();h.copy_(dev,non_blocking=True);b.record();dev.copy_(h,non_blocking=True);c.record();c.synchronize()
            if rep:tm[name].append((a.elapsed_time(b),b.elapsed_time(c)))
    offset_ms={}
    block=min(n,64*2**20)
    for name,h in cand.items():
        extent=ordinary.numel()
        zs=sorted(set(min(extent-block,z) for z in range(0,extent,block)))
        measured=[]
        for off in zs:
            sample=[]
            view=h[off:off+block]
            for repeat in range(3):
                first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
                first.record();view.copy_(dev[:block],non_blocking=True);last.record();last.synchronize()
                if repeat:sample.append(first.elapsed_time(last))
            measured.append(statistics.median(sample))
        offset_ms[name]=measured
    med={k:[statistics.median(v[i] for v in vs) for i in [0,1]] for k,vs in tm.items()}
    best=min(med,key=lambda k:sum(offset_ms[k])/len(offset_ms[k])*n/block+med[k][1])
    detail=dict(bytes=n,median_ms=med,window_bytes=block,window_out_ms=offset_ms,placement={k:placement(v) for k,v in cand.items()},selected=best)
    if best=='registered':
        return reg.t[:ordinary.numel()],reg.t[ordinary.numel():ordinary.numel()+side.numel()],detail,reg
    if reg is not None:reg.close()
    return ordinary,side,detail,None
