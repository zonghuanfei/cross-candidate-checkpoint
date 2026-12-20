"""Draw the four manuscript figures in English and Chinese as SVG files."""
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree
from statistics import mean
import json, math
from collections import Counter
W=Path(__file__).resolve().parent
DATA=json.loads((W/'data/figure_data.json').read_text(encoding='utf8'))
def node(parent,key,**a):
    return SubElement(parent,key,{k.replace('_','-'):str(v) for k,v in a.items()})
def coords(points):return ' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
class Fig:
    def __init__(self,lang,h,title):
        self.lang=lang;self.h=h;self.e=Element('svg',xmlns='http://www.w3.org/2000/svg',width='180mm',height=f'{h*.18:.2f}mm',viewBox=f'0 0 1000 {h}')
        node(self.e,'title').text=title
        self.rect(0,0,1000,h,'#FFFFFF')
    def tr(self,zh,en):return en if self.lang=='en' else zh
    def text(self,x,y,s,z=17,c='#222F40',w=400,align='start',font=None):
        font=font or ('Microsoft YaHei, Arial, sans-serif' if any('\u3400'<=ch<='\u9fff' for ch in s) else 'Arial, sans-serif')
        q=node(self.e,'text',x=x,y=y,fill=c,font_family=font,font_size=z,font_weight=w,text_anchor=align);q.text=s;return q
    def rect(self,x,y,w,h,fill,edge='none',lw=1,rad=0):
        return node(self.e,'rect',x=x,y=y,width=w,height=h,rx=rad,fill=fill,stroke=edge,stroke_width=lw)
    def path(self,d,c='none',lw=1,fill='none',dash=None):
        q=node(self.e,'path',d=d,fill=fill,stroke=c,stroke_width=lw,stroke_linecap='round',stroke_linejoin='round')
        if dash:q.set('stroke-dasharray',dash)
        return q
    def line(self,x1,y1,x2,y2,c='#22314B',lw=1,dash=None):
        return self.path(f'M{x1},{y1}L{x2},{y2}',c,lw,dash=dash)
    def poly(self,p,c,edge='none',lw=1):
        return node(self.e,'polygon',points=coords(p),fill=c,stroke=edge,stroke_width=lw,stroke_linejoin='round')
    def dot(self,x,y,r,c,edge='none',lw=1):return node(self.e,'circle',cx=x,cy=y,r=r,fill=c,stroke=edge,stroke_width=lw)
    def arrow(self,x,y,tox,toy,c,lw=2,head=9):
        self.line(x,y,tox,toy,c,lw); ang=math.atan2(toy-y,tox-x)
        self.poly([(tox,toy),(tox-head*math.cos(ang-.50),toy-head*math.sin(ang-.50)),(tox-head*math.cos(ang+.50),toy-head*math.sin(ang+.50))],c)
    def finish(self,i):
        fold=W/'rebuilt'/self.lang;fold.mkdir(exist_ok=True,parents=True);ElementTree(self.e).write(fold/f'Fig{i}.svg',encoding='utf-8',xml_declaration=True)
def flow(lang):
    f=Fig(lang,417,'Cross');T=f.tr
    dark='#203952';blue='#3F6388';pale='#EAF0F5';mist='#B7C9D6';copper='#A04F2D';copper2='#C57D4B';cream='#F6ECE0';gray='#596471'
    # Chamfered accelerator substrate, with a visibly separate host module below the traces.
    f.poly([(20,57),(34,43),(958,43),(978,56),(978,188),(963,201),(35,201),(20,187)],pale,blue,1.5)
    f.poly([(20,187),(35,201),(963,201),(978,188),(978,196),(963,209),(35,209),(20,196)],'#CDD9E4',blue,1)
    f.text(22,29,'GPU',23,dark,700);f.text(91,29,T('PACE-4 解码','PACE-4 decoding'),17,gray)
    f.text(55,73,T('共享提示','Shared prompt'),16,dark,700)
    f.text(225,73,T('各候选的基底','Candidate bases'),17,dark,700)
    for i in range(4):f.rect(55+i*13,121,11,12,'#6E8DA5' if i!=3 else blue)
    f.line(105,127,137,127,blue,2)
    for i,(y,b) in enumerate([(95,'1'),(127,'2'),(159,'B')]):
        col=copper if i==1 else blue
        f.path(f'M137,127 C157,127 161,{y} 184,{y} H225',col,2.5 if i==1 else 1.6)
        for j in range(3):f.rect(187+j*11,y-4,7.5,8,col if j==2 else ('#E7B48A' if i==1 else mist))
        for j in range(6):
            for k in range(2):
                fill=(copper if i==1 else blue) if j==3 else ('#E7BC97' if i==1 else '#ADBFCE')
                f.rect(225+9*j,y-9+9*k,8,8,fill)
        f.text(285,y-6,'S',15,col,700);f.text(296,y-3,b,11.5,col)
        f.line(278,y,337,y,col,1.5)
    f.line(337,95,337,159,blue,1.6);f.path('M337 127 H374 V207',blue,2.8)
    # Fork state is held on the device; its two dashed branches feed encoder and decoder.
    f.rect(436,79,150,97,'#FFFCF7','#B99569',1.4,3)
    for i in range(7):
        for j in range(3):f.rect(450+11*i,91+10*j,10,9,['#F0D2AC','#DAB88C','#CE9C65'][(i+2*j)%3])
    f.text(551,119,'P',28,'#774C2D',600,'middle',font='Cambria, serif')
    f.text(510,148,T('公共起点','Shared fork state'),16,'#754923',700,'middle')
    f.text(510,167,'72 MiB',15,'#754923',400,'middle')
    f.path('M436 127 H382','#996634',1.5,dash='4 4');f.arrow(382,127,374,127,'#996634',1.5,7)
    f.path('M586 117 H695','#996634',1.5,dash='4 4');f.arrow(695,117,702,117,'#996634',1.5,7)
    f.text(702,73,T('恢复候选 2','Resume candidate 2'),17,copper,700)
    f.path('M679 209 V151 L693 137',copper,2.8);f.arrow(693,137,702,137,copper,2.8,8)
    for i in range(5):
        for j in range(3):f.rect(702+i*10,112+j*10,9,9,'#CE956A' if i==2 else '#DABFA4')
    f.arrow(751,127,811,127,dark,2.2)
    for i in range(5):f.rect(811+i*19,119,15,16,copper if i==4 else '#B1C2D1')
    f.text(702,169,T('接回更新','Reattach updates'),14,gray)
    f.text(824,169,T('输出下一词元','Next token'),14,dark,700)
    # Downward write and upward selective read cross the physical GPU/host boundary.
    f.arrow(374,207,374,261,blue,3.0,11);f.text(357,238,T('整批写出 · 4 位基底压至 2 位','Write all · 4-bit bases to 2 bits'),17,blue,700,'end')
    f.arrow(679,253,679,209,copper,2.8,11);f.text(700,238,T('读回候选 2 所需数据','Read what candidate 2 needs'),17,copper,700)
    f.poly([(26,274),(39,261),(959,261),(974,275),(974,366),(960,379),(40,379),(26,366)],cream,'#9C7655',1.6)
    f.poly([(27,366),(40,379),(960,379),(974,367),(974,373),(960,385),(40,385),(27,372)],'#DFCCB8','#9C7655',1)
    f.text(47,293,T('主机内存','Host memory'),19,'#704E37',700)
    f.text(47,325,'476.25 MiB',24,'#633F2B',700);f.text(47,350,T('32 路 · 第 81 词元','32 candidates · token 81'),14.5,gray)
    for u in (218,538,755):f.line(u,275,u,360,'#D1B99E',1)
    f.text(238,285,T('各候选的两位码','Private two-bit codes'),16.5,dark,700)
    for j,id_ in enumerate(['1','2','B']):
        yy=296+21*j
        f.text(240,yy+13,id_,13,gray)
        for k in range(4):
            x=260+k*62
            if j==1:
                f.rect(x,yy,60,17,'#F8E3D0')
                f.text(x+30,yy+14,('11','10','00','01')[k],15,copper,700,'middle')
            else:
                f.rect(x+3,yy+4,54,9,'#DCD3C7')
        if j==1:f.rect(256,yy-1,252,19,'none',copper,1.6)
    f.text(558,285,T('共享秩二因子','Shared rank-2 factors'),15.8,dark,700)
    for i in range(2):
        for j in range(4):f.rect(570+i*9,299+j*9,8,8,'#7E91A4')
    f.text(596,327,'×',21,gray)
    for i in range(5):
        for j in range(2):f.rect(621+i*9,309+j*9,8,8,'#B79678')
    f.text(558,356,'4.50 MiB',15,'#655341',700)
    f.text(777,285,T('候选辅助状态','Auxiliary state'),15.8,dark,700)
    for j,l in enumerate([T('待归并更新','Pending updates'),T('私有 KV 后缀','Private KV suffix'),T('卷积状态','Convolution state')]):
        yy=300+20*j;f.line(778,yy+4,787,yy+4,copper2,2.5);f.text(795,yy+9,l,14.3,gray)
    f.path('M508 325.5 H521 V253 H679',copper,1.6)
    # The brackets collect the entire factor pair and the entire auxiliary-state list.
    f.path('M674 298 H682 V336 H674 M682 317 H738 V253 H679',copper,1.6)
    f.path('M924 298 H933 V352 H924 M933 325 H946 V253 H738',copper,1.6)
    f.dot(738,253,2.4,copper);f.dot(679,253,3,copper)
    f.finish(1)

def mechanism(lang):
    f=Fig(lang,382,'Cross');T=f.tr
    plum='#703A70';wine='#512F54';warm='#BE8233';ink='#342D37';gray='#6F6570';silver='#D6CBD8'
    f.text(15,28,T('增量矩阵 Δ = S − P','Residual matrix Δ = S − P'),21,ink,700)
    f.text(389,28,T('两种分组的量化范围','Quantization range by grouping axis'),21,ink,700)
    vals=[[-1.20,.02,.90,1.80],[-1.12,.05,.92,1.77],[-1.15,.08,.88,1.74],[-1.18,.11,.95,1.79]]
    x0=66;y0=73;cw=64;hh=33
    for i in range(4):f.text(x0+i*cw+(cw-2)/2,62,str(i+1),15,gray,400,'middle')
    for j,row in enumerate(vals):
        f.text(46,y0+j*hh+22,str(j+1),16,gray,400,'end')
        for i,v in enumerate(row):
            xx=x0+i*cw;yy=y0+j*hh;fg='#F2F1EF' if j!=1 else '#F1DFBF'
            if i==1:fg=['#E5D7E7','#D8C1DA','#C7A5C9','#AF86B2'][j]
            f.rect(xx,yy,62,31,fg)
            if j==1 or i==1:
                f.text(xx+31,yy+22,f'{v:.2f}'.replace('-','−'),18,ink,600 if i==1 else 400,'middle')
    # Row and column braces encode the two axes independently of color.
    f.rect(x0-1,y0+hh-1,4*cw,hh,'none',warm,2.3)
    f.rect(x0+cw-1,y0-1,cw,4*hh,'none',plum,2.3)
    f.text(193,233,T('每行一条候选，每列一个坐标','One candidate per row, one coordinate per column'),14.8,gray,400,'middle')
    # The narrow interval on the long ruler expands onto a second ruler.
    left=421;right=959
    pos=lambda v:left+(v+1.12)/2.89*(right-left)
    top=104;bot=204;u=pos(.02);v=pos(.11)
    f.text(389,71,T('第 2 行 · 同一候选','Row 2 · one candidate'),17,'#84541F',700)
    f.text(right,71,T('极差 2.89','Range 2.89'),16,'#84541F',700,'end')
    f.line(left,top,right,top,'#B69260',2.1)
    for v1 in vals[1]:
        x=pos(v1);f.poly([(x,top-7),(x+5.7,top),(x,top+7),(x-5.7,top)],warm)
    f.text(left,129,'−1.12',15,gray,400,'middle');f.text(right,129,'1.77',15,gray,400,'middle')
    f.rect(u,top-11,v-u,22,'none',plum,1.7)
    f.poly([(u,top+11),(v,top+11),(right,bot),(left,bot)],'#F3ECF3')
    f.line(u,top+11,left,bot,'#C6ACC8',1.2);f.line(v,top+11,right,bot,'#C6ACC8',1.2)
    f.text((left+right)/2,177,T('第 2 列 · 同一坐标','Column 2 · one coordinate'),17,wine,700,'middle')
    f.line(left,bot,right,bot,plum,2)
    for i,num in enumerate([.02,.05,.08,.11]):
        x=left+i*(right-left)/3;f.dot(x,bot,6,'white',plum,2.6);f.text(x,231,f'{num:.2f}',17,wine,700,'middle');f.text(x,254,format(i,'02b'),15,gray,400,'middle')
    f.text(386,254,T('两位码','Two-bit codes'),14,gray,400,'end');f.text(right,276,T('极差 0.09 · 步长 0.03','Range 0.09 · step 0.03'),15,plum,700,'end')
    f.line(16,291,982,291,silver)
    f.text(17,322,T('用秩二因子存刻度','Store the grid as rank-2 factors'),18,ink,700)
    f.text(17,348,T('中心 M、步长 W 分别分解','Factorize M and W separately'),15,gray)
    # Depict two separately factored dense tables at matched spatial coordinates.
    def grid(x,y,a,b,st,col):
        for j in range(b):
            for i in range(a):f.rect(x+i*st,y+j*st,st-.8,st-.8,col)
    grid(389,311,8,6,8,'#BFA6C3');f.text(470,342,'≈',27,ink)
    grid(512,311,2,6,8,'#865887');f.text(542,342,'×',24,gray);grid(576,324,8,2,8,'#B48443')
    f.text(687,327,'144 → 4.50 MiB',22,wine,700);f.text(687,354,T('共享刻度表 · 32 路','Shared tables · 32 candidates'),15,gray)
    f.finish(2)

def timing(lang):
    f=Fig(lang,331,'Pause latency');T=f.tr
    ink='#342D30';orange='#B74737';slate='#535760';gray='#676169';faint='#E4DCDA'
    f.text(13,27,T('整批暂停耗时（ms）','Batch pause latency (ms)'),22,ink,700)
    f.text(984,27,T('三处暂停，每批均省约 14 ms','About 14 ms saved at each pause position'),16,gray,400,'end')
    X=lambda tok:244+(tok-81)*(872-244)/(513-81)
    Y=lambda ms:220-(ms-42)*3.86
    rows=DATA['latency'];series=[[(X(r['tokens']),Y(mean(r['arms'][arm]['pause_ms']))) for r in rows] for arm in ['pace','pacex']]
    # The percentage labels lie inside the opaque band. The outside mean labels
    # need a short break in any grid line passing behind their printed figures.
    label_zones=[(x-25,x+25,y+dy-15,y+dy+3)
                 for seq,dy in zip(series,[-9,21]) for x,y in seq]
    for (x,top),(_,bottom),row in zip(series[0],series[1],rows):
        start=x-78 if row['tokens']==513 else x+8
        label_zones.append((start,start+70,(top+bottom)/2-10,(top+bottom)/2+8))
    for v in (45,55,65,75,85):
        y=Y(v);left=110
        for a,b in sorted((a,b) for a,b,t,btm in label_zones if t<=y<=btm):
            if a>left:f.line(left,y,a,y,faint,1)
            left=max(left,b)
        if left<895:f.line(left,y,895,y,faint,1)
        f.text(97,y+5,str(v),15,gray,400,'end')
    f.poly(series[0]+series[1][::-1],'#F9EDE8')
    # Markers cover the ends of the vertical connectors at the exact measured coordinates.
    for r,(x,top),(other_x,bottom) in zip(rows,series[0],series[1]):
        assert x==other_x
        stem=f.line(x,top,x,bottom,'#917A69',1.7)
        stem.set('id',f'latency-span-{r["tokens"]}')
        side=-1 if r['tokens']==513 else 1
        f.text(x+side*12,(top+bottom)/2+5,f'−{r["cut"]:.2f}%',15.5,ink,600,'end' if side==-1 else 'start')
    for i,(seq,col) in enumerate(zip(series,[slate,orange])):
        path='M'+' L'.join(f'{x} {y}' for x,y in seq);f.path(path,col,3.1,dash='10 5' if i==0 else None)
        for j,(x,y) in enumerate(seq):
            val=mean(rows[j]['arms'][['pace','pacex'][i]]['pause_ms'])
            if i==0:f.rect(x-4.7,y-4.7,9.4,9.4,'white',col,2.2)
            else:f.dot(x,y,5.6,col,'white',1)
            f.text(x,y-9 if i==0 else y+21,f'{val:.2f}',16,col,700,'middle')
    f.text(905,series[0][-1][1]+5,'PACE',17,slate,700)
    f.text(905,series[1][-1][1]+5,'Cross',17,orange,700)
    f.line(110,234,895,234,'#7D7071',1)
    for r in rows:
        x=X(r['tokens']);f.line(x,234,x,240,'#647479',1);f.text(x,257,str(r['tokens']),17,ink,700,'middle')
    f.text(13,257,T('暂停位置（词元）','Pause position (token)'),15,gray)
    # Align the two timing rows with their measured pause positions.
    cx=[X(r['tokens']) for r in rows]
    for j,r in enumerate(rows):
        for k,(arm,col) in enumerate([('pace',slate),('pacex',orange)]):
            v=r['arms'][arm];f.text(cx[j],288+k*23,f'{mean(v["save_ms"]):.2f} + {mean(v["restore_ms"]):.2f}',15.5,col,600,'middle')
    f.line(14,264,985,264,'#B7C2C4',1)
    f.text(14,288,T('PACE · 存出 + 恢复','PACE · write + restore'),15.2,slate,600)
    f.text(14,311,T('Cross · 存出 + 恢复','Cross · write + restore'),15.2,orange,600)
    f.finish(3)

def ablation(lang):
    f=Fig(lang,380,'Paired grouping-axis effects');T=f.tr
    ink='#243349';gray='#5B6570';iris='#2769A1';rust='#AE4775';grid='#DFE3E8'
    f.text(17,28,T('首选词元一致率变化（百分点）','Change in top-1 token agreement (percentage points)'),21,ink,700)
    f.dot(655,22,5.7,iris);f.text(670,28,'ARC-Challenge',15,ink)
    f.poly([(829,15.5),(835.5,22),(829,28.5),(822.5,22)],'none',rust,2.1);f.text(845,28,'MMLU-Pro',15,ink)
    X=lambda x:90+(x-6.6)/(10.35-6.6)*588
    Y=lambda y:280-(y+1.5)*24.6
    left,right=87,688
    for val in [-1,0,2,4,6,8]:
        y=Y(val);f.line(left,y,right,y,'#887C88' if val==0 else grid,1.5 if val==0 else 1,'5 4' if val==0 else None)
        f.text(70,y+5,str(val).replace('-','−'),15,gray,400,'end')
    f.text(685,Y(0)-6,T('一致率持平','Equal agreement'),14.5,gray,400,'end')
    f.line(left,292,right,292,gray,1)
    for val in [7,8,9,10]:
        x=X(val);f.line(x,292,x,298,gray,1);f.text(x,317,str(val),15,gray,400,'middle')
    ys=[]
    items=[]
    for r in DATA['ablation']:
        a,b=r['row'],r['dense'];dx=a['error_pct']-b['error_pct'];dy=b['agreement_pct']-a['agreement_pct'];x,y=X(dx),Y(dy);ys.append(dy);items.append((x,y,r))
    # Draw hollow points last; near-coincident points remain outlined and retain exact locations.
    for x,y,r in sorted(items,key=lambda p:p[2]['suite']):
        g=node(f.e,'g');node(g,'title').text=f"{r['suite']} · {r['question_id']}"
        if r['suite']=='ARC-Challenge':node(g,'circle',cx=x,cy=y,r=5.8,fill=iris,stroke='white',stroke_width=1.15)
        else:node(g,'polygon',points=coords([(x,y-6.5),(x+6.5,y),(x,y+6.5),(x-6.5,y)]),fill='none',stroke=rust,stroke_width=2.1)
    f.text((left+right)/2,346,T('状态重建误差的降幅（百分点）','Reduction in state reconstruction error (percentage points)'),17,ink,700,'middle')
    # Plot the overall mean on the same vertical scale as the question-level points.
    f.line(716,54,716,306,'#C1B8C2',1)
    ym=Y(mean(ys));xx=752
    f.text(741,ym-24,T('平均一致率增益','Mean agreement gain'),16,gray,600)
    f.poly([(xx,ym-7),(xx+7,ym),(xx,ym+7),(xx-7,ym)],iris)
    f.text(774,ym+5,T('+2.67 个百分点','+2.67 pp'),17,ink,600)
    f.line(741,224,974,224,grid,1)
    f.text(741,250,T('32 题的重建误差均下降','Lower error on all 32 questions'),15,gray,600)
    f.text(741,276,'17.54% → 9.60%',17,ink,600)
    f.text(741,299,T('逐候选 → 跨候选','Within- → cross-candidate'),14.7,gray)
    f.finish(4)
if __name__=='__main__':
    for lang in ('zh','en'):
        for fn in (flow,mechanism,timing,ablation):fn(lang)
