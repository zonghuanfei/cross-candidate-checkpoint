from wide_group import GroupActive
import torch
class PersistentPace(GroupActive):
    def __init__(self,group):
        super().__init__(group);self.pool={}
        for l in range(48):
            for b,area in [(group,self.big),(1,self.small)]:
                self.pool[l,b]=dict(v=self.layout.views(area[:,l,:]),time=torch.full((1,),-1,dtype=torch.int32,device='cuda'),
                    bad=torch.zeros(1,dtype=torch.int32,device='cuda'),saved=torch.empty(b,dtype=torch.int32,device='cuda'),mapping=torch.empty(b,dtype=torch.int32,device='cuda'))
    def __call__(self,orig,**kw):
        b=len(kw['mixed_qkv']);p=kw['A_log'].data_ptr()
        if b in (1,self.group):
            l=self.bykey.setdefault(p,len(self.bykey))
            self.layers.setdefault((p,b),self.pool[l,b])
        return super().__call__(orig,**kw)
    def check_tick(self,n):
        entries=[v for (_,b),v in self.layers.items() if b==self.group]
        assert len(entries)==48
        for v in entries:
            assert int(v['time'])+1==n and not int(v['bad']) and torch.all(v['v']['NPTR'][1:]==n%8),('pace',n,int(v['time']),torch.unique(v['v']['NPTR'][1:]).tolist())
