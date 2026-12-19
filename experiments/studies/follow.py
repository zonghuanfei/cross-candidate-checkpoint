"""Prospective second screen to separate reference precision from DASC pruning."""
from study_rd import *
import study_rd
import follow_formats as F
from root4_kernels import store_root4
from score import means
from pace_dasc import HeadArchive
import statistics

NEW=['root4','root4_drop32','root4_drop16','plain8_drop32','plain8_drop16']
class RefArchive(Archive):
    def init(self,maps):
        H=np.array(json.loads((R/'dasc_masks.json').read_text())['horizons'])
        for name in NEW:
            width=np.full(2304,2)
            if '_drop' in name:
                den=int(name.split('drop')[-1]);width[H.flatten().argsort(kind='stable')[:2304//den]]=0
            maps[name]=width.tolist()
        super().init(maps)
        self.q4=torch.empty((48,48,128,64),dtype=torch.uint8,device='cuda')
        self.s4=torch.empty((48,48,128,2),dtype=torch.float16,device='cuda')
        self.blobs['bulk16']['root']=72*2**20
        for name in NEW:
            if name.startswith('root4'):self.blobs[name]['root']=self.q4.numel()+self.s4.numel()*2
    def move(self,tag,ls,i,inc):
        if tag!='bulk16' and not tag.startswith('root4'):return super().move(tag,ls,i,inc)
        b=self.blobs[tag];o=b['off'];w=b['bits'];r=self.ptrs(ls);c=self.chunk
        rb=4 if tag.startswith('root4') else 0
        if inc:F.restore[(32,32,c*48)](self.A,r,self.q4,self.s4,self.gpu,o,w,i,*self.args,rb,num_warps=4)
        else:
            if rb:store_root4[(128,48,c)](r,self.q4,self.s4,i,48)
            F.headers[(256,48,c)](self.A,r,self.q4,self.s4,self.temp,w,i,*self.args,rb,False,num_warps=4)
            F.factor[(96,c)](self.temp,self.gpu,o,w,i,48,num_warps=8)
            F.encode[(256,48,c)](self.A,r,self.q4,self.s4,self.gpu,o,w,i,*self.args,rb,num_warps=4)

def rounds(st,items,tags,long,where,seed):
    target=R/(where+'.json');rows=json.loads(target.read_text()) if target.exists() else []
    seen={(r['j'],r['pause'],r['tag'],r['mode']) for r in rows}
    items=items.copy();random.Random(seed).shuffle(items)
    for it in items:
        j=it['index'];lengths=(81,513) if long and it['rank']<2 else (81,)
        tasks=[(p,t,m) for p in lengths for t in tags for m in ('fixed8','free')]
        random.Random(seed+j+190).shuffle(tasks);bk=bankref(st,it)
        for p,t,m in tasks:
            if (j,p,t,m) in seen:continue
            rows.append(trial(st,it,p,t,m,bk));writejson(target,rows)
        print(where,j,len(rows),flush=True)
    return rows

@torch.inference_mode()
def main():
    study_rd.TAGS=tuple(list(study_rd.TAGS)+NEW+['bulk16'])
    breadth_trial.MultiLengthArchive=RefArchive
    pool=json.loads((R/'breadth_questions.json').read_text())
    dev=[v for v in pool if v['rank'] in (6,7)]
    hold=[v for v in pool if v['rank']<4]
    tuning=next(v for v in pool if v['rank']==4)
    st=newstudy(dev+hold+[tuning]);st.arc.init(json.loads((R/'learned.json').read_text()))
    # Isolate the effect of changing the fork anchor and replacing a few heads.
    screen_tags=['pacex','plain8','bulk16',*NEW]
    from audit_follow import audit
    audit(st,tuning,NEW)
    bk=st.source(dev[0])
    for t in screen_tags:trial(st,dev[0],81,t,'free',bk)
    rows=rounds(st,dev,screen_tags,False,'follow_pilot',10215);v=means(rows,81);c=v['pacex']
    base=v['plain8'];winners=[];elig={}
    for t in NEW:
        q=v[t];saved=1-q['total']/c['total'];speed=1-q['pause']/c['pause']
        elig[t]=bool(q['top1']>=c['top1']-1 and q['accuracy']>=c['accuracy']-3 and ((saved>=.05 and speed>=-.03) or (speed>=.03 and saved>=0)) and q['total']<base['total'])
    for group in [['root4'],NEW[1:]]:
        ok=[t for t in group if elig[t]]
        if ok:winners.append(max(ok,key=lambda t:(v[t]['top1'],-v[t]['total'],-v[t]['pause'])))
    writejson(R/'follow_select.json',dict(selected=winners,eligible=elig,means=v));print('FOLLOW_LOCK',winners,flush=True)
    if winners:
        # Match DASC to the selected triple if present; otherwise match the four-bit anchor.
        comparator=winners[-1];b=st.arc.blobs[comparator];p=st.ctrl.pace;p.prepare_tail(1)
        budget=b['zs'][-1]+b['root']+p.tail_width*32*48
        H=torch.tensor(json.loads((R/'dasc_masks.json').read_text())['horizons'],dtype=torch.float64)
        dasc=HeadArchive(st.arc,budget,H)
        s0=st.arc.save;r0=st.arc.restore
        st.arc.save=lambda t,ls:dasc.save(st.arc.side) if t=='dnew' else s0(t,ls)
        st.arc.restore=lambda t,ls,k,s,r:dasc.restore(st.arc.side) if t=='dnew' else r0(t,ls,k,s,r)
        old=st.ctrl.set;st.ctrl.set=lambda t,n=2:old('pace' if t=='dnew' else t,n)
        st.start(tuning['index'],'pace',82,st.source(tuning)['paths'])
        for n in range(1,82):st.step('pace',n)
        ls=st.obs.current(32);st.arc.setup_at(st.aux,st.obs,ls,81);snap=p.big.clone()
        opts=[(1024,8),(2048,8),(4096,8),(2048,32)];tm={}
        for rep in range(4):
            random.Random(rep+4562).shuffle(opts)
            for cfg in opts:
                dasc.tile,dasc.chunk=cfg;p.big.copy_(snap);a=stamp();dasc.save(st.arc.side);stamp();dasc.restore(st.arc.side);b=stamp()
                if rep:tm.setdefault(str(cfg),[]).append((b-a)*1000)
        best=min(opts,key=lambda c:statistics.median(tm[str(c)]));dasc.tile,dasc.chunk=best
        p.big.copy_(snap);st.step('pace',82);st.end();del snap
        writejson(R/'follow_dasc.json',dict(matched_to=comparator,chosen=best,samples=tm,**dasc.info))
        tags=['pacex',*winners,'dnew']
        for pause in (81,513):
            for t in tags:trial(st,hold[0],pause,t,'free',st.source(hold[0]))
        rows=rounds(st,hold,tags,True,'follow_formal',90227);assert len(rows)==36*len(tags)
    print('FOLLOW_DONE',flush=True)
if __name__=='__main__':main()
