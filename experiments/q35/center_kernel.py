"""GPU realization of the shared orthogonal component and stream-private low-rank coefficients."""
import torch,triton,triton.language as tl
from frontier_kernel import common_tc
@triton.jit
def features(X,A,BB,AL,BI,U,PROJ,E,GATES,KK,B:tl.constexpr,R:tl.constexpr,G:tl.constexpr,CENTER:tl.constexpr):
    h=tl.program_id(0);group=tl.program_id(1)
    i=tl.arange(0,G);r=tl.arange(0,G*2);d=tl.arange(0,128);j=tl.arange(0,R);b=group*G+i;b2=group*G+r//2
    x=tl.load(X+b2[:,None]*10240+(r%2)[:,None]*2048+(h//3)*128+d[None,:],mask=b2[:,None]<B,other=0.).to(tl.float32)
    x=x*tl.rsqrt(tl.sum(x*x,1)+1.e-6)[:,None]*tl.where(r%2==0,0.08838834764831845,1.)[:,None]
    u=tl.load(U+(h*128+d[:,None])*R+j[None,:]);p=tl.dot(x.to(tl.bfloat16),u).to(tl.bfloat16)
    tl.store(PROJ+((b2*48+h)*2+r%2)[:,None]*R+j[None,:],p,mask=b2[:,None]<B)
    q=tl.load(X+b[:,None]*10240+(h//3)*128+d[None,:],mask=b[:,None]<B,other=0.).to(tl.float32)
    k=tl.load(X+b[:,None]*10240+2048+(h//3)*128+d[None,:],mask=b[:,None]<B,other=0.).to(tl.float32)
    k=k*tl.rsqrt(tl.sum(k*k,1)+1e-6)[:,None];q=q*(tl.rsqrt(tl.sum(q*q,1)+1e-6)*.08838834764831845)[:,None]
    if CENTER:
        all_back=tl.dot(p,tl.trans(u))
        # Store residual keys from odd rows. Each live branch writes exactly once.
        tl.store(E+((h*B+b2)[:,None]*128+d[None,:]),x-all_back,mask=((r%2==1)&(b2<B))[:,None])
    ag=tl.load(A+b*48+h,mask=b<B,other=0.).to(tl.float32)+tl.load(BI+h).to(tl.float32)
    beta=tl.sigmoid(tl.load(BB+b*48+h,mask=b<B,other=0.).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    alpha=tl.exp(-tl.exp(tl.load(AL+h).to(tl.float32))*(tl.maximum(ag,0.)+tl.log(1.+tl.exp(-tl.abs(ag)))))
    off=(h*B+b)*2
    tl.store(GATES+off,alpha,mask=b<B);tl.store(GATES+off+1,beta,mask=b<B);tl.store(KK+h*B+b,tl.sum(q*k,1),mask=b<B)
@triton.jit
def branch(X,C,PROJ,BASE,GATES,KK,DELTA,Y,B:tl.constexpr,R:tl.constexpr,V:tl.constexpr,MODE:tl.constexpr):
    z=tl.program_id(0);h=z%48;b=z//48;v=tl.program_id(1)*V+tl.arange(0,V);r=tl.arange(0,R)
    c=tl.load(C+(z*128+v[:,None])*R+r[None,:]).to(tl.float32)
    qp=tl.load(PROJ+z*2*R+r).to(tl.float32);kp=tl.load(PROJ+(z*2+1)*R+r).to(tl.float32)
    a=tl.load(GATES+(h*B+b)*2);beta=tl.load(GATES+(h*B+b)*2+1);kq=tl.load(KK+h*B+b)
    preq=tl.sum(c*qp[None,:],1);prek=tl.sum(c*kp[None,:],1)
    if MODE!=0:
        preq+=tl.load(BASE+z*256+v);prek+=tl.load(BASE+z*256+128+v)
    val=tl.load(X+b*10240+4096+h*128+v).to(tl.float32);u=(val-a*prek)*beta
    if MODE!=0:tl.store(DELTA+(h*B+b)*128+v,u)
    tl.store(C+(z*128+v[:,None])*R+r[None,:],c*a+u[:,None]*kp[None,:])
    tl.store(Y+z*128+v,a*preq+u*kq)
@triton.jit
def shared(A,DELTA,E,GATES,B:tl.constexpr,T:tl.constexpr,MODE:tl.constexpr):
    h=tl.program_id(0);v=tl.program_id(1)*T+tl.arange(0,T);d=tl.program_id(2)*T+tl.arange(0,T);b=tl.arange(0,B)
    loc=(h*128+v[:,None])*128+d[None,:];a=tl.load(A+loc).to(tl.float32)
    if MODE==1:
        al=tl.sum(tl.load(GATES+(h*B+b)*2),0)/B
        u=tl.load(DELTA+(h*B+b[None,:])*128+v[:,None]);k=tl.load(E+(h*B+b[:,None])*128+d[None,:])
        corr=tl.dot(u,k)/B
    else:
        al=tl.load(GATES+h*B*2);u=tl.load(DELTA+(h*B)*128+v);k=tl.load(E+(h*B)*128+d)
        corr=u[:,None].to(tl.float32)*k[None,:].to(tl.float32)
    tl.store(A+loc,a*al+corr)
class Bank:
    def __init__(self,root,U,b,mode='center',v=16,t=32):
        r=U.shape[-1];self.b=b;self.r=r;self.mode={'independent':0,'center':1,'one':2}[mode];self.v=v;self.t=t
        self.U=U.contiguous().bfloat16();self.root=root;self.g=8 if b==8 else 16
        def create(s,dt):return torch.empty(s,dtype=dt,device=root.device)
        self.C=create((b,48,128,r),torch.bfloat16);self.A=create((48,128,128),torch.bfloat16) if self.mode else None
        self.proj=create((b,48,2,r),torch.bfloat16);self.base=create((b,48,2,128),torch.float32) if self.mode else self.C
        self.e=create((48,b,128),torch.bfloat16) if self.mode else self.C;self.delta=torch.empty_like(self.e) if self.mode else self.C
        self.gates=create((48,b,2),torch.float32);self.kk=create((48,b),torch.float32);self.y=create((b,1,48,128),torch.bfloat16)
        self.reset()
    def reset(self):
        co=self.root.float()@self.U.float();self.C.copy_(co)
        if self.mode:self.A.copy_(self.root.float()-co@self.U.float().transpose(-1,-2))
    def run(self,x,a,beta,al,bi):
        b=self.b;r=self.r;g=self.g
        features[(48,triton.cdiv(b,g))](x,a,beta,al,bi,self.U,self.proj,self.e,self.gates,self.kk,b,r,g,self.mode!=0,num_warps=4,num_stages=1)
        if self.mode:common_tc[(48,triton.cdiv(b,8),4)](x,self.A,self.base,b,8,16,32,num_warps=4,num_stages=1)
        branch[(b*48,128//self.v)](x,self.C,self.proj,self.base,self.gates,self.kk,self.delta,self.y,b,r,self.v,self.mode,num_warps=4)
        if self.mode:shared[(48,128//self.t,128//self.t)](self.A,self.delta,self.e,self.gates,b,self.t,self.mode,num_warps=4,num_stages=1)
        return self.y
