import json, collections,random,time
from pathlib import Path
import numpy as np
import torch
from breadth_trial import Study, MultiLengthArchive,R,B,T,writejson
from abl2026_timer import stamp
from formats import *
from screen import power,rq,dsq
from pc_independent_trial import Control
import breadth_trial

# Both time windows have exactly one pending PACE token. Every format resumes the same decoder.
original_control=Control.set
def use(self,tag,n=2):
    return original_control(self,'pace' if tag in TAGS else tag,n)
Control.set=use
TAGS=('trim8','mix8','mixtrim','triple6','triplemix','dsq2','dsq4','z25','z2r','z4r','plain8')
def packet(s,tag):
    return s.blobs[tag]
class Archive(MultiLengthArchive):
    def __init__(self,ctl):
        super().__init__(ctl);self.P=ctl.pace;self.A=self.P.big
        self.L=48;self.H=48;self.chunk=4;layout=self.P.layout
        self.args=(48,48,self.A.shape[-1],layout.fields['S'][0],layout.fields['SC'][0])
        self.U=layout.fields['UB'][0]
        self.gpu=torch.empty(self.packed.host.numel()+64,device='cuda',dtype=torch.uint8)
        self.host=self.packed.host.view(-1)
        self.qroot=torch.empty((48,48,128,128),device='cuda',dtype=torch.int8)
        self.groot=torch.empty((48,48,128),device='cuda',dtype=torch.float16)
        self.temp=torch.empty((self.chunk,48,2,128,128),device='cuda')
        self.dense=torch.empty((self.chunk,48,32,128,128),device='cuda')
        self.blobs={};self.roots=None
    def init(self,maps):
        for name in TAGS:
            if name.startswith('dsq'):
                width=int(name[-1]);step=32*48*(2048*width+512)
                self.blobs[name]=dict(zs=[l*step for l in range(49)],root=0);continue
            if name.startswith('z'):
                rate={'z25':2.5,'z2r':2.,'z4r':4.}[name];step=int(32*48*16384*rate/8)
                self.blobs[name]=dict(zs=[l*step for l in range(49)],root=72*2**20 if name.endswith('r') else 0,rate=rate);continue
            w=torch.tensor(maps.get(name,[2]*2304),dtype=torch.int32).reshape(48,48)
            n=torch.where(w>0,2048+32*2048*w,0).flatten().long()
            off=torch.cat((torch.zeros(1,dtype=torch.long),n.cumsum(0)))
            ids=(w.flatten()==0).nonzero().flatten().int().cuda()
            self.blobs[name]=dict(bits=w.cuda(),off=off[:-1].int().cuda(),zs=off[::48].tolist(),root=72*2**20 if name=='triple6' else self.qroot.numel()+2*self.groot.numel(),drop=ids)
        assert all(b['zs'][-1]<=self.host.numel() for b in self.blobs.values())
    def ptrs(self,ls):
        if self.roots is None:
            self.roots=torch.tensor([s['root'].data_ptr() for s in ls],dtype=torch.int64,device='cuda')
        return self.roots
    def move(self,tag,ls,i,inc):
        v=self.blobs[tag];c=self.chunk;args=self.args;roots=self.ptrs(ls)
        if tag.startswith('dsq'):
            bits=int(tag[-1])
            if inc:ds_restore[(32,32,c*48)](self.A,self.gpu,i,*args,bits,num_warps=4)
            else:ds_pack[(48,32,c)](self.A,self.gpu,i,*args,bits,num_warps=8,enable_fp_fusion=False)
            return
        if tag.startswith('z'):
            region=self.gpu[v['zs'][i]:v['zs'][i+c]];res=v['root']>0
            if inc:transform(self.dense,region,v['rate'],3,True)
            z_convert[(32,32,c*48)](self.A,self.dense,roots,i,*args,res,inc,num_warps=4)
            if not inc:transform(self.dense,region,v['rate'],3,False)
            return
        b=v['bits'];o=v['off'];q8=tag!='triple6'
        if inc:
            restore[(32,32,c*48)](self.A,roots,self.qroot,self.groot,self.gpu,o,b,i,*args,q8,num_warps=4)
        else:
            if q8:make_anchor[(128,48,c)](roots,self.qroot,self.groot,i,48,48,num_warps=4)
            headers[(256,48,c)](self.A,roots,self.qroot,self.groot,self.temp,b,i,*args,q8,tag in ('trim8','mixtrim','triplemix'),num_warps=4)
            factor[(96,c)](self.temp,self.gpu,o,b,i,48,num_warps=8)
            encode[(256,48,c)](self.A,roots,self.qroot,self.groot,self.gpu,o,b,i,*args,q8,num_warps=4)
    def save(self,tag,ls):
        if tag not in self.blobs:return super().save(tag,ls)
        q=self.blobs[tag];tr=self.packed;side=self.side;main=torch.cuda.current_stream()
        assert self.P.pending_count==1
        with torch.cuda.stream(tr.side_stream):
            side.move(False);side.host.copy_(side.raw,non_blocking=True)
        for i in range(0,48,self.chunk):
            lo,hi=q['zs'][i],q['zs'][i+self.chunk]
            self.move(tag,ls,i,False)
            tr.copy.wait_stream(main)
            with torch.cuda.stream(tr.copy):self.host[lo:hi].copy_(self.gpu[lo:hi],non_blocking=True)
        with torch.cuda.stream(tr.copy):self.P.transfer(tr.host,32,0,True,skip_core=True)
        return q['zs'][-1]+side.raw.numel()+self.P.tail_width*32*48
    def restore(self,tag,ls,keep,slot,row):
        if tag not in self.blobs:return super().restore(tag,ls,keep,slot,row)
        assert (keep,slot,row)==(32,0,0)
        q=self.blobs[tag];tr=self.packed;side=self.side;main=torch.cuda.current_stream()
        with torch.cuda.stream(tr.side_stream):
            side.raw.copy_(side.host,non_blocking=True);side.move(True)
        for i in range(0,48,self.chunk):
            lo,hi=q['zs'][i],q['zs'][i+self.chunk]
            with torch.cuda.stream(tr.copy):self.gpu[lo:hi].copy_(self.host[lo:hi],non_blocking=True)
            main.wait_stream(tr.copy);self.move(tag,ls,i,True)
        with torch.cuda.stream(tr.copy):self.P.transfer(tr.host,32,0,False,skip_core=True)
        main.wait_stream(tr.copy);main.wait_stream(tr.side_stream)
        if 'drop' in q and q['drop'].numel():drop_tail[(q['drop'].numel(),32)](self.A,q['drop'],48,48,self.A.shape[-1],self.U)
breadth_trial.MultiLengthArchive=Archive

def base_state(p,l):
    v=p.pool[l,32]['v'];s=v['S'][1:].int()
    return ((torch.stack((s&15,s>>4),-1).flatten(-2).float()-8)*v['SC'][1:].float().repeat_interleave(64,-1)).transpose(0,1).contiguous()

def learn(st,items):
    # Use additional full layers in the three development questions. No held-out answers.
    total={s:torch.zeros((48,48,3),device='cuda',dtype=torch.float64) for s in ('minmax','trim')}
    for it in items:
        bank=st.source(it);st.start(it['index'],'pace',514,bank['paths'])
        for n in range(1,515):
            st.step('pace',n)
            if n not in (81,513):continue
            st.ctrl.pace.check_tick(n);ls=st.obs.current(32)
            for l in range(48):
                x=base_state(st.ctrl.pace,l);r=ls[l]['root'].float()
                g=(r.abs().amax(-1,keepdim=True)/127.).half().float().clamp_min(2**-24)
                r=((r/g).round().clamp(-127,127)*g)[:,None]
                y=x-r
                for k,v in total.items():
                    if k=='trim':lo=y.topk(2,dim=1,largest=False).values[:,1];hi=y.topk(2,dim=1).values[:,1]
                    else:lo=y.amin(1);hi=y.amax(1)
                    m=power((lo+hi)*.5)[:,None];w=power((hi-lo)/3).clamp_min(2**-24)[:,None]
                    for j,lev in enumerate((1,3,7)):
                        step=w*(3./lev)
                        z=((y-m)/step+lev*.5).round().clamp(0,lev)
                        e=rq(r+m+(z-lev*.5)*step)-x
                        v[l,:,j]+=e.square().mean((1,2,3)).double()
        st.end();print('LEARN',it['index'],flush=True)
    H=np.array(json.loads((R/'dasc_masks.json').read_text())['horizons']);drop=np.argsort(H,axis=None)[:144]
    result={}
    for k,tag in [('minmax','mix8'),('trim','mixtrim')]:
        v=total[k].cpu().numpy();w=np.full((48,48),2)
        for l in range(48):
            cost=v[l,:,0]-v[l,:,1];gain=v[l,:,1]-v[l,:,2]
            low=cost.argsort()[:6];gain[low]=-np.inf;high=gain.argsort()[-6:]
            w[l,low]=1;w[l,high]=3
        result[tag]=w.flatten().tolist()
    w=np.full(2304,2);w[drop]=0;result['triple6']=w.tolist()
    w=np.asarray(result['mixtrim']).copy();w[drop]=0;result['triplemix']=w.tolist()
    writejson(R/'learned.json',result);return result

def newstudy(items):
    st=Study(items);return st
def trial(st,it,p,tag,mode,bank):
    r=st.trial(it,p,tag,mode,bank)
    if tag in TAGS:r['root_bytes']=st.arc.blobs[tag]['root']
    return r

def bankref(st,it,p=81):
    j=it['index'];bank=st.source(it)
    if str(p) not in bank['reference']:
        length=p+8;st.start(j,'native',length,bank['paths'])
        for n in range(1,length+1):
            T['score_after']=p if n>p else 100000;st.step('native',n)
        assert all(len(v)==8 for v in T['top'])
        bank['reference'][str(p)]=[list(v) for v in T['top']]
        st.end()
    return bank
