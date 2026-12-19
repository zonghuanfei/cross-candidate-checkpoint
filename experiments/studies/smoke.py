from types import SimpleNamespace
import torch
from wide_pace_init import SlotLayout,Quantizer
from pace_dasc import HeadArchive

def smoke():
    lay=SlotLayout(Quantizer(4,'k',64),4,2,128,128,m=8,buffer_bits=8)
    b,nl=32,2
    buf=torch.zeros((b+1,nl,lay.nbytes),device='cuda',dtype=torch.uint8)
    q=SimpleNamespace(big=buf,layout=lay,pending_count=1)
    base=SimpleNamespace(ctl=SimpleNamespace(pace=q),packed=SimpleNamespace(host=torch.empty(buf.numel(),pin_memory=True,dtype=torch.uint8),copy=torch.cuda.Stream(),side_stream=torch.cuda.Stream()))
    a=HeadArchive(base,b*(4*8844+nl*2*132),torch.arange(8).double().view(2,4))
    for l in range(nl):
        v=lay.views(buf[:,l,:])
        for k in ('S','UB','KB'):v[k].random_(1,100)
        for k in ('SC','KBS','UBS'):v[k].fill_(.01)
        v['NPTR'].fill_(1)
        v['GCUR'].fill_(-.125);v['GB'].fill_(-.125)
    snap=buf.clone();ii=torch.arange(1,33,device='cuda')
    for tile in (1024,2048,4096):
        a.tile=tile;buf.copy_(snap)
        for i in range(0,b,8):a.move(i,8,False)
        buf.zero_()
        for i in range(0,b,8):a.move(i,8,True)
        for l in range(nl):
            orig=lay.read(lay.views(snap[:,l,:]),ii)
            actual=lay.read(lay.views(buf[:,l,:]),ii)
            assert torch.equal(actual,torch.where(a.mask[l][None,:,None,None],orig,0)),tile
    print('KERNEL_SMOKE_OK',flush=True)
