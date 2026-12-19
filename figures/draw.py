"""Draw the six bilingual figures from the data shipped with Cross. Uses only the standard library."""
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree
from statistics import mean
import json, math
BASE=Path(__file__).resolve().parent
DATA=json.loads((BASE/'data/figure_data.json').read_text(encoding='utf8'))
INK='#172C40';GRAY='#536376';HAIR='#BDCAD3';GRID='#DCE3E9';WHT='#FFFFFF'
BLUE='#205A8C';ORANGE='#B45325';VIOLET='#684780';RED='#A33346'
def elem(root,kind,**kw):
    return SubElement(root,kind,{k.replace('_','-'):str(v) for k,v in kw.items()})
class Canvas:
    def __init__(self,lang,h,name):
        self.lang=lang
        self.svg=Element('svg',xmlns='http://www.w3.org/2000/svg',width='180mm',height=f'{.18*h:.3f}mm',viewBox=f'0 0 1000 {h}')
        elem(self.svg,'title').text=name
        self.box(0,0,1000,h,WHT)
    def L(self,en,cn):return en if self.lang=='en' else cn
    def t(self,x,y,s,z=17,c=INK,w=400,a='start',face=None):
        face=face or ('Microsoft YaHei, Arial, sans-serif' if any('\u3400'<=v<='\u9fff' for v in str(s)) else 'Arial, sans-serif')
        el=elem(self.svg,'text',x=x,y=y,font_size=z,fill=c,font_weight=w,text_anchor=a,font_family=face);el.text=str(s);return el
    def center(self,x,y,s,z=17,c=INK,w=400):return self.t(x,y,s,z,c,w,'middle')
    def end(self,x,y,s,z=17,c=INK,w=400):return self.t(x,y,s,z,c,w,'end')
    def box(self,x,y,w,h,fill,edge='none',sw=1,r=0):
        return elem(self.svg,'rect',x=x,y=y,width=w,height=h,fill=fill,stroke=edge,stroke_width=sw,rx=r)
    def path(self,d,c=INK,w=1,ds=None,fill='none'):
        q=elem(self.svg,'path',d=d,fill=fill,stroke=c,stroke_width=w,stroke_linecap='round',stroke_linejoin='round')
        if ds:q.set('stroke-dasharray',ds)
        return q
    def line(self,x,y,u,v,c=INK,w=1,ds=None):return self.path(f'M{x},{y} L{u},{v}',c,w,ds)
    def poly(self,pts,fill,edge='none',w=1):
        return elem(self.svg,'polygon',points=' '.join(f'{x:.2f},{y:.2f}'for x,y in pts),fill=fill,stroke=edge,stroke_width=w)
    def point(self,x,y,r,fill,edge='none',w=1):
        return elem(self.svg,'circle',cx=x,cy=y,r=r,fill=fill,stroke=edge,stroke_width=w)
    def diamond(self,x,y,r,fill,edge='none',w=1):return self.poly([(x-r,y),(x,y-r),(x+r,y),(x,y+r)],fill,edge,w)
    def arrow(self,x,y,u,v,c=INK,w=1.9,size=8):
        # Shaft and tip are a single filled outline.
        d=math.hypot(u-x,v-y)
        assert d>size
        a,b=(u-x)/d,(v-y)/d
        def xy(p,q):return (x+p*a-q*b,y+p*b+q*a)
        h=d-size;t=w/2;k=.47*size
        self.poly([xy(0,t),xy(h,t),xy(h,k),(u,v),xy(h,-k),xy(h,-t),xy(0,-t)],c)
    def finish(self,i,folder):
        dest=folder/self.lang;dest.mkdir(parents=True,exist_ok=True)
        ElementTree(self.svg).write(dest/f'Fig{i}.svg',encoding='utf-8',xml_declaration=True)

def grouping(lang,folder):
    f=Canvas(lang,337,'The same value on two quantization grids')
    L=f.L
    ochre='#9C5116';purple='#584795';slate='#24394A'
    f.t(17,28,L('Residuals after the fork','分叉后的状态增量'),20,INK,700)
    f.center(184,60,L('State coordinate','状态坐标'),16,GRAY,600)
    x0=56;y0=99;dx=64;dy=43
    arr=[['−0.91','0.02','0.85','1.76'],['−1.12','0.05','0.92','1.77'],['−1.07','0.08','0.90','1.69'],['−1.03','0.11','0.88','1.73']]
    for k in range(4):
        f.center(x0+(k+.5)*dx,86,k+1,16,purple if k==1 else GRAY,700 if k==1 else 400)
        f.center(30,y0+(k+.5)*dy+6,'b'+str(k+1),16,ochre if k==1 else GRAY,700 if k==1 else 400)
    for i,row in enumerate(arr):
        for j,v in enumerate(row):
            x=x0+dx*j;y=y0+dy*i
            bg=slate if i==j==1 else '#F9E5CB' if i==1 else '#E7E4F6' if j==1 else '#F1F4F7'
            f.box(x+.8,y+.8,dx-1.6,dy-1.6,bg)
            col=WHT if i==j==1 else ochre if i==1 else purple if j==1 else '#657485'
            if not i==j==1:f.center(x+dx/2,y+dy/2+6,v,17,col,700 if i==1 or j==1 else 400)
    f.box(x0,y0+dy,4*dx,dy,'none',ochre,1.8)
    f.box(x0+dx,y0,dx,4*dy,'none',purple,1.8)
    f.box(x0+dx,y0+dy,dx,dy,slate)
    f.center(x0+1.5*dx,y0+dy*1.5+6,'0.05',18,WHT,700)
    f.path('M312,163.5 H335 V89 H409',ochre,2).set('stroke-linecap','butt')
    f.path('M152,271 V285 H346 V246 H409',purple,2).set('stroke-linecap','butt')
    for cy,colour in [(89,ochre),(246,purple)]:
        f.poly([(415,cy),(406,cy-4.25),(406,cy+4.25)],colour)
    f.t(17,319,L('Each row is one candidate.','每行代表一条候选。'),16,GRAY)
    for k,(y,c,title,values,step,decoded) in enumerate([(89,ochre,L('Within one candidate','同一候选内分组'),['−1.12','−0.157','0.807','1.77'],'0.963','−0.157'),
                                    (246,purple,L('Across candidates','跨候选分组'),['0.02','0.05','0.08','0.11'],'0.030','0.050')]):
        f.t(385,y-55 if k else y-61,title,20,c,700)
        f.end(981,y-55 if k else y-61,L('Step ≈ ','步长 ≈ ')+step if not k else L('Step = ','步长 = ')+step,17,c,600)
        xs=[421+171*j for j in range(4)]
        f.line(xs[0],y,xs[-1],y,c,1.7)
        for j,x in enumerate(xs):
            f.center(x,y-16,['00','01','10','11'][j],16,c if j==1 else GRAY,700 if j==1 else 400)
            f.point(x,y,6.1,c if j==1 else WHT,c,2.3)
            f.center(x,y+30,values[j],17.5,c if j==1 else INK,700 if j==1 else 400)
        if k==0:
            x=421+513*(.05+1.12)/2.89
            f.poly([(x,y),(x-5,y-10),(x+5,y-10)],INK)
            f.center(x,y-17,'0.05',15,INK,700)
        f.t(385,y+61,L('Reconstruction','重建值'),16,GRAY)
        f.t(545,y+61,'0.05',18,INK,700)
        f.arrow(596,y+55,638,y+55,c,1.8,7)
        f.t(653,y+61,decoded,18,c,700)
        f.end(981,y+61,L('Error ','绝对误差 ')+('≈ 0.207' if k==0 else '= 0'),16,c,600)
    f.line(376,163,983,163,HAIR)
    f.finish(1,folder)

def paths(lang,folder):
    f=Canvas(lang,372,'Batch write and selective restore')
    L=f.L;blue='#255F90';rust='#A54825';muted='#607282'
    f.t(13,26,L('Write all candidates','整批写出'),20,blue,700)
    f.end(986,26,L('Read candidate 2','读回候选 2'),20,rust,700)
    f.box(9,41,982,130,'#F1F5F9')
    f.box(9,227,982,135,'#FCF5EC')
    f.line(10,171,990,171,'#A5BACB',1.25)
    f.box(75,227,890,128,'#FFFCF7','#6B8397',1.65,4)
    f.t(22,66,'GPU',16,INK,700)
    f.t(22,252,L('Host','主机'),16,INK,700)
    def matrix(x,y,bg,focus,cols=5,rows=3,ts=8):
        for i in range(rows):
            for j in range(cols):
                c=focus if (i+2*j)%5 in (0,1) else bg
                f.box(x+j*ts,y+i*ts,ts-1.3,ts-1.3,c)
    # Branches share the input and fork state. The code rows have distinct owners.
    for j in range(4):f.box(56+14*j,99.5,11,13,'#6382A0')
    f.center(82.5,143,L('Prompt','提示'),16,INK)
    f.line(109,106,122,106,blue,1.75).set('stroke-linecap','butt')
    for i,(y,tag) in enumerate([(72,'1'),(106,'2'),(140,'B')]):
        f.path(f'M122,106 C141,106 143,{y} 162,{y} H165',blue,1.7)
        f.box(165,y-14,86,28,WHT,'#7294AF',1.2,2.5)
        matrix(170,y-11.35,'#B9CDE0','#527FA8',6,3,8)
        f.t(224,y+4,'S',15,blue,600)
        f.t(235,y+7,tag,12,blue,600)
        f.line(251,y,271,y,blue,1.75).set('stroke-linecap','butt')
    f.line(271,72,271,140,blue,1.75)
    f.point(271,106,2.65,blue)
    f.arrow(271,106,299.5,106,blue,1.95)
    f.box(299,79,130,54,'#FFFFFF',blue,1.45,3)
    f.center(364,101,L('Fit grids','拟合网格'),16.5,blue,700)
    f.center(364,121,L('Pack codes','打包编码'),15.5,blue)
    f.box(468,59.5,123,93,'#FFFEFB','#AA8D62',1.3,3)
    matrix(488,72,'#EBD3A8','#C39250',6,3,8)
    f.t(550,92,'P',22,'#624524',700,face='Cambria, serif')
    f.center(529.5,117,L('Fork state','公共起点'),16,'#775322',600)
    f.center(529.5,139,'72 MiB',16,'#775322')
    # A dashed connection on each side of P, with a full dash at each end.
    def fork_link(start,tip,n):
        sign=1 if tip>start else -1
        pitch=(abs(tip-start)-8)/(n-.42)
        for j in range(n-1):
            x=start+sign*j*pitch
            f.line(x,106,x+sign*(pitch*.58-1),106,'#96682E',1.8)
        f.arrow(start+sign*(n-1)*pitch,106,tip,106,'#96682E',1.8,8)
    fork_link(468,428.5,4)
    fork_link(591,644.5,6)
    f.box(644,79,133,54,WHT,rust,1.5,3)
    f.center(710.5,101,L('Rebuild base','重建基底'),16,rust,700)
    f.center(710.5,121,L('Apply updates','接回更新'),15,rust)
    f.arrow(777,106,810.75,106,rust,1.9)
    matrix(810,91.65,'#EBC6AF','#B76640',5,3,10)
    f.arrow(858.4,106,899.75,106,rust,1.9)
    for i in range(4):f.box(899+i*16,98.5,13,15,rust if i==3 else '#D8AD92')
    f.center(929.5,143,L('Next token','下一个词元'),16,INK,600)
    # One frame holds the complete batch. Only the selected fields feed the return path.
    f.arrow(364,133,364,227.45,blue,2.45,10)
    f.end(348,204,L('476.25 MiB to host','写入主机 476.25 MiB'),16,blue,600)
    f.arrow(710.5,241,710.5,132.55,rust,2.45,10)
    f.t(727,204,L('Selected fields only','仅读取所选字段'),16,rust,600)
    f.box(385,271,239,45,'none',rust,1.2)
    f.center(206,263,L('Private codes','私有两位码'),16.5,INK,700)
    f.center(504.5,263,L('Shared factors','共享因子'),16.5,INK,700)
    f.center(823.5,263,L('Auxiliary state','辅助状态'),16.5,INK,700)
    for i in range(3):
        y=272+i*16
        c=rust if i==1 else '#ACB6BB'
        f.end(98,y+11,['1','2','B'][i],13.5,c,600)
        for j in range(11):f.box(108+j*18,y,16,11,c if i==1 else '#D3D7D9')
        for j in range(3):f.box(730.5+j*63,y,60,11,[rust,'#D08257','#B46236'][j] if i==1 else '#D3D7D9')
    f.box(104,286,204,15,'none',rust,1.2)
    f.box(727,286,193,15,'none',rust,1.2)
    for i,letter in enumerate(['M','W']):
        x=399+i*115
        f.t(x,300,letter,18,'#725122',600,face='Cambria, serif')
        matrix(x+26,276.65,'#D9C6A2','#A17B42',2,5,7)
        f.center(x+51,299,'×',16,GRAY)
        matrix(x+63,287.15,'#D9C6A2','#A17B42',5,2,7)
    for x in (351,659):f.line(x,251,x,345,'#D1C1B1',1)
    f.center(206,342,'288 MiB',16,INK,600)
    f.center(504.5,342,'4.50 MiB',16,INK,600)
    f.center(823.5,342,'183.75 MiB',16,INK,600)
    f.path('M308,293.5 H326 V241 H710.5',rust,1.95).set('stroke-linecap','butt')
    f.path('M624,293.5 H636 V241',rust,1.95).set('stroke-linecap','butt')
    f.path('M727,293.5 H710.5 V241',rust,1.95).set('stroke-linecap','butt')
    f.point(636,241,3,rust);f.point(710.5,241,3,rust)
    f.finish(2,folder)



def mechanism_results(lang,folder):
    f=Canvas(lang,365,'Equal-storage comparisons on paired snapshots')
    L=f.L;dot='#205D8D';line='#8F4061';quiet='#566B80'
    f.t(16,24,L('Change in top-1 agreement (pp)','首选词元一致率变化（百分点）'),19,INK,700)
    f.point(490,18,3.9,dot)
    f.t(503,24,'ARC-Challenge',15.5,INK,500)
    f.diamond(641,18,4.5,WHT,line,1.6).set('stroke-linejoin','round')
    f.t(655,24,'MMLU-Pro',15.5,INK,500)
    x0,x1=60,731;floor=294
    X=lambda x:x0+(x-6.6)*(x1-x0)/3.85
    Y=lambda y:floor-(y+1.6)*26.35
    rows=DATA['ablation'];pos=0;ys=[];xs=[]
    f.box(x0,Y(0),x1-x0,floor-Y(0),'#FAF1EF')
    for v in [-1,0,2,4,6,8]:
        y=Y(v)
        f.line(x0-4,y,x0,y,quiet,1.1)
        if v!=-1:f.line(x0,y,x1,y,quiet if not v else GRID,1.3 if not v else .9,'5 4' if not v else None)
        f.end(46,y+5,str(v).replace('-','−'),15,GRAY)
    f.line(x0,floor,x1,floor,GRAY)
    for v in [7,8,9,10]:
        x=X(v);f.line(x,floor,x,floor+5,GRAY)
        f.center(x,floor+25,str(v),15,GRAY)
    for r in rows:
        u=r['row']['error_pct']-r['dense']['error_pct']
        v=r['dense']['agreement_pct']-r['row']['agreement_pct']
        xs.append(u);ys.append(v);pos+=int(v>0)
        if r['suite']=='ARC-Challenge':
            f.point(X(u),Y(v),3.35 if r['index']==23 else 3.9,dot)
        else:
            mark=f.diamond(X(u),Y(v),9.0 if r['index']==9 else 4.5,WHT,line,1.6)
            mark.set('stroke-linejoin','round')
    # The leader ends on the upper-left edge. Both observations keep their exact coordinates.
    j=next(k for k,r in enumerate(rows) if r['index']==9)
    px,py=X(xs[j]),Y(ys[j])
    f.path(f'M{px-55},{py-22} h17 L{px-4.5},{py-4.5}',GRAY,1.18).set('stroke-linecap','butt')
    f.end(px-62,py-17,L('Two questions','两题接近重合'),14,GRAY)
    f.center((x0+x1)/2,349,L('Reduction in state error (percentage points)','重建误差降幅（百分点）'),17,INK,600)
    f.end(x1-8,Y(0)-8,L('No change','一致率不变'),14.5,GRAY)
    f.end(x1-8,floor-11,L('Lower agreement','一致率下降'),15,'#8B463D',500)
    f.line(753,46,753,296,HAIR)
    for y,val,caption,detail in [(84,'32 / 32',L('Lower state error','重建误差降低'),L('17.54% to 9.60%','17.54% 降至 9.60%')),
                                 (207,f'{pos} / 32',L('Higher agreement','首选词元一致率提高'),L(f'Mean gain  {mean(ys):.2f} pp',f'平均提高 {mean(ys):.2f} 个百分点'))]:
        f.t(777,y,val,23,INK,700)
        f.t(777,y+29,caption,16.5,INK,600)
        f.t(777,y+55,detail,15.5,quiet)
    f.line(777,164,977,164,GRID)
    f.finish(3,folder)

def savings(lang,folder):
    f=Canvas(lang,255,'Distribution of paired differences by dataset')
    L=f.L;cols=['#984926','#2C6091','#664787']
    x0,x1=212,838;X=lambda x:x0+(x1-x0)*x/7
    f.t(15,23,L('Dataset','数据集'),17,INK,600)
    f.t(x0,23,L('Pause time saved over independent 2-bit quantization (ms)','相对逐候选两位量化节省的暂停时间（ms）'),17,INK,600)
    f.end(972,23,L('Mean (ms)','均值（ms）'),16,INK,600)
    for k in range(8):
        if k:f.line(X(k),38,X(k),218,HAIR,1,'2 4')
        f.center(X(k),241,k,15,GRAY)
    for j,suite in enumerate(['OpenBookQA','CommonsenseQA','LogiQA']):
        row=[r['row64']-r['pacex'] for r in DATA['paired'] if r['suite']==suite]
        value=mean(row);y=67+59*j;col=cols[j]
        f.t(15,y+6,suite,17.2,col,600)
        f.line(x0,y,x1,y,GRID,.85)
        stack=[]
        for v in sorted(row):
            x=X(v)
            for off in [0,-10,10,-20,20,-30,30]:
                if all((x-u)**2+(y+off-w)**2>9.7**2 for u,w in stack):break
            else:raise ValueError('Insufficient swarm height')
            stack.append((x,y+off))
            f.point(x,y+off,4.6,col,WHT,.85)
        xx=X(value)
        f.poly([(xx,y-16),(xx-5,y-25),(xx+5,y-25)],INK)
        f.end(972,y+6,f'{value:.2f}',18.5,col,700)
    f.line(877,38,877,218,HAIR)
    f.path(f'M{x0},38 V218 H{x1}',GRAY,1.25)
    f.finish(4,folder)

def access(lang,folder):
    f=Canvas(lang,298,'One candidate or the full batch')
    L=f.L;slate='#174D78';copper='#A34C22'
    data={(r['width'],r['keep']):r for r in DATA['selective_restore']}
    f.t(18,25,L('Readback through the first new token','从读回到首个新词元'),19,INK,700)
    f.diamond(468,19,6,copper)
    f.t(482,25,L('One candidate','单路恢复'),16,copper,600)
    f.point(650,19,5.3,slate)
    f.t(664,25,L('Full batch','整批恢复'),16,slate,600)
    f.line(781,6,781,278,HAIR)
    f.center(890,25,L('Total pause saved','总暂停节省'),16.5,INK,700)
    f.center(890,47,L('One restored (ms)','只恢复一路（ms）'),15,GRAY)
    left=153;right=736
    X=lambda v:left+(v+4)*(right-left)/44
    f.center(56,65,L('Batch size','候选数'),15.3,GRAY,600)
    f.t(X(0)+9,64,L('Faster with Cross','Cross 读回更快'),15,GRAY)
    f.arrow(X(0)+159,59,X(0)+201,59,GRAY,1.15,6)
    f.box(X(-4)-34,76,X(0)-X(-4)+34,151,'#FCF0EA')
    for tick in [0,10,20,30,40]:
        if tick:
            # Allow white space under the value labels on the second and third rows.
            spans={10:[(76,138),(162,227)],40:[(76,189),(213,227)]}.get(tick,[(76,227)])
            for a,b in spans:f.line(X(tick),a,X(tick),b,GRID,1,'3 4')
        else:f.line(X(0),76,X(0),227,GRAY,1.35).set('stroke-linecap','butt')
        f.center(X(tick),247,str(tick),15,GRAY)
    for j,b in enumerate([16,32,128]):
        y=99+51*j
        one=data[b,1]['savings_ms'];all_=data[b,b]['savings_ms']
        a=one['restore_ms'];v=all_['restore_ms']
        f.center(56,y+6,str(b),18,INK,600)
        f.line(X(a),y,X(v),y,'#8798A5',1.8)
        f.diamond(X(a),y,6.6,copper)
        f.point(X(v),y,6.2,slate)
        f.end(X(a)-14,y+5,f'−{abs(a):.2f}',16,copper,600)
        f.t(X(v)+13,y+5,f'+{v:.2f}',16,slate,600)
        f.center(890,y+6,f"+{one['pause_ms']:.2f}",18,INK,600)
    f.line(X(-4)-34,227,right,227,GRAY,1.15)
    f.center((left+right-34)/2,281,L('Readback time saved, native minus Cross (ms)','读回节省时间，原生格式减去 Cross（ms）'),16.5,INK,600)
    f.center(890,263,L('Write + readback','整批写出与单路读回'),15.5,GRAY)
    f.finish(5,folder)

def length(lang,folder):
    f=Canvas(lang,340,'Effect of the private suffix length')
    L=f.L
    f.t(14,25,L('Batch pause latency (ms)','整批暂停耗时（ms）'),19,INK,700)
    f.end(982,25,L('24 questions at each position','每个暂停位置均为同一批 24 道题'),15.7,GRAY)
    rows=DATA['latency'];a,b=114,785
    X=lambda p:a+(b-a)*(p-81)/432
    Y=lambda v:256-4.88*(v-44)
    for v in [45,55,65,75,85]:
        f.end(66,Y(v)+5,v,15,GRAY)
        f.line(146 if v==65 else 77,Y(v),752 if v in (65,85) else 799,Y(v),'#DEE5EB',1)
    def dashed(p,q,col,square):
        x,y=p;u,v=q
        d=math.hypot(u-x,v-y)
        dx=(u-x)/d;dy=(v-y)/d
        inset=5/dx if square else 6/(dx+abs(dy))+1.25
        visible=d-2*inset
        dash=7 if square else 2
        count=round((visible+4)/(dash+4))
        gap=(visible-count*dash)/(count-1)
        def point(t):return f'{x+t*dx:.4f},{y+t*dy:.4f}'
        parts=[]
        for k in range(count):
            t=inset+k*(dash+gap)
            parts.append(f'M{point(0 if k==0 else t)} L{point(d if k==count-1 else t+dash)}')
        f.path(' '.join(parts),col,2.15)
    for i,(tag,txt,col) in enumerate([('pace',L('Native 4-bit','原生四位'),'#505B6E'),('row64',L('Independent 2-bit','逐候选两位'),'#985D1A'),('pacex','Cross','#AC3045')]):
        ys=[mean(r['arms'][tag]['pause_ms'])for r in rows]
        pts=[(X(r['tokens']),Y(y))for r,y in zip(rows,ys)]
        if i==2:f.path('M'+' L'.join(f'{x},{y}' for x,y in pts),col,3)
        else:
            for p,q in zip(pts,pts[1:]):dashed(p,q,col,i==0)
        for j,((x,y),v) in enumerate(zip(pts,ys)):
            if i==0:f.box(x-5,y-5,10,10,WHT,col,2.1)
            elif i==1:f.diamond(x,y,6,WHT,col,2)
            else:f.point(x,y,5.7,col)
        f.t(819,pts[-1][1]+[5.5,2,9][i],txt,16,col,700)
    for j,r in enumerate(rows):
        x=X(r['tokens'])
        for k,(tag,c) in enumerate([('pace','#505B6E'),('pacex','#AC3045')]):
            m=mean(r['arms'][tag]['pause_ms']);y=Y(m)+(-11.75 if not k else 22.65)
            f.center(x,y,f'{m:.2f}',16,c,600)
        f.center(x,294,r['tokens'],16,INK,600)
        f.line(x,272,x,277,GRAY)
    f.line(77,272,799,272,GRAY,1.2)
    f.center(438,324,L('Generated tokens at the pause','暂停时已生成的词元数'),16.5,INK,600)
    f.finish(6,folder)
def main(folder):
    for lang in ('en','zh'):
        for draw in (grouping,paths,mechanism_results,savings,access,length):draw(lang,folder)
if __name__=='__main__':main(BASE/'rebuilt')
