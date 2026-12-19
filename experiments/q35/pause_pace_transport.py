"""Contiguous PACE packet and a direct whole-slot transfer, both without changing its recurrent operator."""
import torch
class Transport:
    def __init__(self,active):
        self.a=active;self.count=-1
    def shape(self):
        a=self.a;n=a.pending_count
        if self.count!=n:
            self.count=n;self.width=a.compact+a.tail_width
            self.scratch=torch.empty((a.group,48,self.width),device='cuda',dtype=torch.uint8)
            self.cpu=torch.empty_like(self.scratch,device='cpu',pin_memory=True)
            self.full_cpu=torch.empty_like(a.big[1:],device='cpu',pin_memory=True)
    def transfer(self,keep,slot,save,full=False,arena=None):
        self.shape();a=self.a;b=a.group if save else keep
        arr=a.big[1:] if b==a.group else a.small[1:]
        if full:
            target=self.full_cpu if arena is None else arena[:self.full_cpu.numel()].view_as(self.full_cpu)
            h=target if b==a.group else target[slot:slot+1]
            if save:h.copy_(arr,non_blocking=True)
            else:
                arr.copy_(h,non_blocking=True)
                if b==1:a.single_time.fill_(1)
            return
        scratch=self.scratch[:b];flat=scratch.view(b*48,self.width)
        target=self.cpu if arena is None else arena[:self.cpu.numel()].view_as(self.cpu)
        cpu=target if b==a.group else target[slot:slot+1]
        if not save:scratch.copy_(cpu,non_blocking=True)
        blob=arr.view(b*48,-1);p=0
        for off,w in a.fld:
            field=blob[:,off:off+w];dst=flat[:,p:p+w];p+=w
            if save:dst.copy_(field)
            else:field.copy_(dst)
        v=a.layout.views(blob)
        for name,dt,shape,off,n in a.extra_fields:
            dst=flat[:,p+off:p+off+n].view(dt).view(b*48,*shape)
            field=v[name] if name=='GCUR' else v[name][:,:,:a.pending_count]
            if save:dst.copy_(field)
            else:field.copy_(dst)
        if save:cpu.copy_(scratch,non_blocking=True)
        else:
            if not a.pending_count:v['GCUR'].zero_()
            v['NPTR'].fill_(a.pending_count)
            if b==1:a.single_time.fill_(1)
