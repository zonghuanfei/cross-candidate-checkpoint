import ctypes as C
from pathlib import Path
import torch
call=C.CDLL(str(Path(__file__).resolve().parent/'zbridge.so')).rd_zfp
call.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_size_t,C.c_size_t,C.c_size_t,C.c_double,C.c_int]
call.restype=C.c_size_t

def transform(x,raw,rate,dim,decode):
    assert x.dtype==torch.float32 and x.is_contiguous() and raw.is_contiguous() and raw.dtype==torch.uint8
    nx=128; ny=128 if dim==3 else x.numel()//128; nz=x.numel()//16384 if dim==3 else 0
    assert raw.numel()*8==x.numel()*rate
    n=call(x.data_ptr(),raw.data_ptr(),raw.numel(),nx,ny,nz,rate,decode)
    assert n==raw.numel(),(n,raw.numel(),rate,dim,decode)
