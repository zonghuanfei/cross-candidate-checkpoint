"""A common recurrent checkpoint plus request-local updates on a live decoding frontier."""
import torch,triton,triton.language as tl
@triton.jit
def common_tc(X,S,BASE,B:tl.constexpr,G:tl.constexpr,NQ:tl.constexpr,DV:tl.constexpr):
    h=tl.program_id(0);g=tl.program_id(1);c=tl.program_id(2)
    r=tl.arange(0,NQ);b=g*G+r//2;d=tl.arange(0,128);v=c*DV+tl.arange(0,DV)
    x=tl.load(X+b[:,None]*10240+((r%2)[:,None]*2048)+(h//3)*128+d[None,:],mask=(b[:,None]<B)&(r[:,None]<2*G),other=0.).to(tl.float32)
    x=x*tl.rsqrt(tl.sum(x*x,1)+1.e-6)[:,None]*tl.where(r%2==0,0.08838834764831845,1.)[:,None]
    s=tl.load(S+(h*128+v[:,None])*128+d[None,:])
    y=tl.dot(x.to(S.dtype.element_ty),tl.trans(s))
    tl.store(BASE+((b*48+h)*2+(r%2))[:,None]*128+v[None,:],y,mask=(r[:,None]<2*G)&(b[:,None]<B))
@triton.jit
def common_mv(X,S,BASE,DV:tl.constexpr):
    h=tl.program_id(0);b=tl.program_id(1);v=tl.program_id(2)*DV+tl.arange(0,DV);d=tl.arange(0,128)
    q=tl.load(X+b*10240+(h//3)*128+d).to(tl.float32);k=tl.load(X+b*10240+2048+(h//3)*128+d).to(tl.float32)
    s=tl.load(S+(h*128+v[:,None])*128+d[None,:]).to(tl.float32)
    q=q*tl.rsqrt(tl.sum(q*q,0)+1.e-6)*0.08838834764831845;k=k*tl.rsqrt(tl.sum(k*k,0)+1.e-6)
    off=(b*48+h)*256+v
    tl.store(BASE+off,tl.sum(q[None,:]*s,1));tl.store(BASE+off+128,tl.sum(k[None,:]*s,1))
@triton.jit
def local(X,A,BB,AL,BI,BASE,KEY,VAL,LOG,TIME,Y,M:tl.constexpr,TK:tl.constexpr,MAP=None,MAPPED:tl.constexpr=False):
    j=tl.program_id(0);b=j//48;h=j%48;kh=h//3;d=tl.arange(0,128);pos=tl.load(TIME)
    slot=b
    if MAPPED:slot=tl.load(MAP+b)
    sid=slot*48+h
    q=tl.load(X+b*10240+kh*128+d).to(tl.float32);k=tl.load(X+b*10240+2048+kh*128+d).to(tl.float32);v=tl.load(X+b*10240+4096+h*128+d).to(tl.float32)
    q=q*tl.rsqrt(tl.sum(q*q,0)+1.e-6)*0.08838834764831845;k=k*tl.rsqrt(tl.sum(k*k,0)+1.e-6)
    ag=tl.load(A+j).to(tl.float32)+tl.load(BI+h).to(tl.float32);beta=tl.sigmoid(tl.load(BB+j).to(tl.float32)).to(BB.dtype.element_ty).to(tl.float32)
    lg=-tl.exp(tl.load(AL+h).to(tl.float32))*(tl.maximum(ag,0.)+tl.log(1.+tl.exp(-tl.abs(ag))))*1.4426950408889634
    prev=tl.load(LOG+sid*M+tl.maximum(pos-1,0),mask=pos>0,other=0.);now=prev+lg
    bq=tl.load(BASE+j*256+d).to(tl.float32)*tl.exp2(now);bk=tl.load(BASE+j*256+128+d).to(tl.float32)*tl.exp2(now)
    for group in range(0,tl.cdiv(pos,TK)):
        t=group*TK+tl.arange(0,TK);active=t<pos
        pastk=tl.load(KEY+((slot*16+kh)*M+t[:,None])*128+d[None,:],mask=active[:,None],other=0.).to(tl.float32)
        u=tl.load(VAL+(sid*M+t[:,None])*128+d[None,:],mask=active[:,None],other=0.).to(tl.float32)
        gg=tl.load(LOG+sid*M+t,mask=active,other=now)
        coef=tl.exp2(now-gg)
        wq=tl.sum(pastk*q[None,:],1)*coef;wk=tl.sum(pastk*k[None,:],1)*coef
        bq+=tl.sum(wq[:,None]*u,0);bk+=tl.sum(wk[:,None]*u,0)
    up=(v-bk)*beta
    if h%3==0:tl.store(KEY+((slot*16+kh)*M+pos)*128+d,k)
    tl.store(VAL+(sid*M+pos)*128+d,up);tl.store(LOG+sid*M+pos,now)
    tl.store(Y+j*128+d,bq+up*tl.sum(k*q,0))
def allocate(b,m,dtype=torch.bfloat16,device='cuda'):
    def z(shape,dt):return torch.empty(shape,device=device,dtype=dt)
    return (z((b,48,2,128),torch.float32),z((b,16,m,128),dtype),z((b,48,m,128),dtype),z((b,48,m),torch.float32),z((b,1,48,128),torch.bfloat16))
def step(x,a,beta,al,bi,root,buf,t,tag='tc',g=8,dv=32,tk=16,idx=None,dst=None):
    b=len(x);base,keys,up,lg,y=buf
    if tag=='tc':
        common_tc[(48,triton.cdiv(b,g),128//dv)](x,root,base,b,g,max(16,triton.next_power_of_2(2*g)),dv,num_warps=4,num_stages=1)
    else:
        common_mv[(48,b,128//dv)](x,root,base,dv,num_warps=4)
    if dst is not None:y=dst
    local[(b*48,)](x,a,beta,al,bi,base,keys,up,lg,t,y,keys.shape[2],tk,idx,idx is not None,num_warps=4)
    return y
