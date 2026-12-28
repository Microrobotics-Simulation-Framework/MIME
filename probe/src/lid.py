"""Soft disc in a square room driven by its lid. Speed = curl of a cubic spline potential (volume kept exactly); disc = points with place and stretch.
python lid.py OUT.json n=64 dt=.05 e=.25 var=mid|end|one T=20 G=.1 mu=.01 rho=1 rest=0|1 st=start stretch"""
import numpy as np,sys,json,time
import scipy.sparse as sp
from scipy.sparse.linalg import splu
class Spl:
    def __init__(s,n):
        s.n=n;s.m=n+3;s.k=np.r_[[0]*3,np.linspace(0,1,n+1),[1]*3]
    def b(s,x):
        """first index, values, slopes, bends of the 4 cubic splines at x"""
        n,k=s.n,s.k;c=np.clip((x*n).astype(int),0,n-1);i=c+3
        def up(N,p):
            R=np.zeros((p+1,len(x)));
            for r in range(p):
                t=N[r]/(k[i+r+1]-k[i+r+1-p]);R[r]+=t*(k[i+r+1]-x);R[r+1]+=t*(x-k[i+r+1-p])
            return R
        def der(N,p):
            R=np.zeros((p+1,len(x)))
            for r in range(p):
                t=p*N[r]/(k[i+r+1]-k[i+r+1-p]);R[r]-=t;R[r+1]+=t
            return R
        N0=np.ones((1,len(x)));N1=up(N0,1);N2=up(N1,2);N3=up(N2,3);return c,N3.T,der(N2,3).T,der(der(N1,2),3).T
    def rows(s,x,y,what):
        cx,X0,X1,X2=s.b(x);cy,Y0,Y1,Y2=s.b(y);X=(X0,X1,X2);Y=(Y0,Y1,Y2);m=s.m
        J=((cx[:,None]+np.arange(4))[:,:,None]*m+(cy[:,None]+np.arange(4))[:,None,:]).reshape(len(x),16)
        return J,[(X[a][:,:,None]*Y[b][:,None,:]).reshape(len(x),16) for a,b in what]
def main(out,n=64,dt=.05,e=.25,var='mid',T=20.,G=.1,mu=.01,rho=1.,passes=3,x0=.6,y0=.5,R=.2,lid=1.,rest=0,st=1.):
    n=int(n);S=Spl(n);m=S.m;gp,gw=np.polynomial.legendre.leggauss(4);q=((np.arange(n)[:,None]+(gp+1)/2)/n).ravel();w1=np.tile(gw/2/n,n)
    QX,QY=[a.ravel() for a in np.meshgrid(q,q,indexing='ij')];QW=np.outer(w1,w1).ravel();NQ=len(QX)
    def mat(J,V): return sp.csr_matrix((V.ravel(),(np.repeat(np.arange(len(J)),16),J.ravel())),(len(J),m*m))
    J,(P01,P10,P11,P20,P02)=S.rows(QX,QY,[(0,1),(1,0),(1,1),(2,0),(0,2)])
    U_,V_=mat(J,P01),mat(J,-P10);D1,D2=mat(J,2*P11),mat(J,P02-P20);D=sp.diags(QW)
    M=(U_.T@D@U_+V_.T@D@V_).tocsc()*rho;K=(D1.T@D@D1+D2.T@D@D2).tocsc()*mu
    I,Jy=np.meshgrid(np.arange(m),np.arange(m),indexing='ij');free=((I>1)&(I<m-2)&(Jy>1)&(Jy<m-2)).ravel();fr=np.nonzero(free)[0]
    psib=np.zeros((m,m));psib[2:m-2,m-2]=-lid/(3*n);psib=psib.ravel()        # slope along y at the lid = lid speed
    def vel(c,x,y):
        x=np.clip(x,0,1);y=np.clip(y,0,1);JJ,(a,b)=S.rows(x,y,[(0,1),(1,0)]);cc=c[JJ];return (a*cc).sum(1),-(b*cc).sum(1)
    # disc points
    h=.5/n;g=np.arange(-R,R,R/round(R/h/1.0))+R/round(R/h/1.0)/2
    nr=int(np.ceil(R*n*2.2));gr,gwr=np.polynomial.legendre.leggauss(3);nb=int(np.ceil(nr/3));rr=((np.arange(nb)[:,None]+(gr+1)/2)/nb*R).ravel();rw=np.tile(gwr/2/nb*R,nb)
    px,py,pw=[],[],[]
    for r,w in zip(rr,rw):
        k=max(8,int(np.ceil(2*np.pi*r*n*2.2)));th=2*np.pi*(np.arange(k)+.5*(len(px)%2))/k;px.append(x0+r*np.cos(th));py.append(y0+r*np.sin(th));pw.append(np.full(k,w*r*2*np.pi/k))
    px,py,pw=map(np.concatenate,(px,py,pw));Np=len(px);F=np.tile(np.eye(2),(Np,1,1))
    if st!=1.: px,py=x0+st*(px-x0),y0+(py-y0)/st;F=np.tile(np.diag([st,1/st]),(Np,1,1))
    def grad(x,y):
        """rows of slope of speed: L = [[u_x,u_y],[v_x,v_y]]"""
        JJ,(a,b,c)=S.rows(np.clip(x,0,1),np.clip(y,0,1),[(1,1),(0,2),(2,0)]);return JJ,a,b,-c
    def Lof(c,x,y): JJ,a,b,d=grad(x,y);cc=c[JJ];a=(a*cc).sum(1);return np.stack([np.stack([a,(b*cc).sum(1)],-1),np.stack([(d*cc).sum(1),-a],-1)],1)
    def solve(tau,W,x,y,Fm,F0,ge,H):
        """density/tau; stretch read = F0 + ge*(L Fm); H: extra 2*H*(rate of C)*length on rate of C (value given = coefficient of |sym(Fm' L Fm)|^2 x2)"""
        A=M/tau+K;f=rho/tau*(U_.T@(QW*W[0])+V_.T@(QW*W[1]))
        JJ,a,b,d=grad(x,y);rows=[]
        for i in range(2):
            for j in range(2):
                Vv=(a*Fm[:,0,j,None]+b*Fm[:,1,j,None]) if i==0 else (d*Fm[:,0,j,None]-a*Fm[:,1,j,None]);rows.append((i,j,Vv))
        if rest:      # same energy less G (det F - 1): no pull at rest
            RR={(i,j):Vv for i,j,Vv in rows}
            for Vv,f0 in ((RR[0,0]-RR[1,1],F0[:,0,0]-F0[:,1,1]),(RR[0,1]+RR[1,0],F0[:,0,1]+F0[:,1,0])):
                B=mat(JJ,Vv);A=A+B.T@sp.diags(pw*G*ge)@B;f=f-B.T@(pw*G*f0)
        else:
          for i,j,Vv in rows:
            B=mat(JJ,Vv);A=A+B.T@sp.diags(pw*G*ge)@B;f=f-B.T@(pw*G*F0[:,i,j])
        if H:
            R_={(i,j):Vv for i,j,Vv in rows}
            for i in range(2):
                for j in range(2):
                    Vv=.5*sum(Fm[:,k,i,None]*R_[k,j]+Fm[:,k,j,None]*R_[k,i] for k in range(2));B=mat(JJ,Vv);A=A+B.T@sp.diags(pw*H)@B
        A=A.tocsr();c=psib.copy();r=(f-A@psib)[fr];Aff=A[fr][:,fr].tocsc();lu=splu(Aff,permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0.);c[fr]=lu.solve(r);return c
    def inv(c,t,y):
        """z with z + t*speed(z) = y"""
        z=[y[0].copy(),y[1].copy()]
        for _ in range(40):
            u=vel(c,*z);nz=[y[0]-t*u[0],y[1]-t*u[1]];er=max(abs(nz[0]-z[0]).max(),abs(nz[1]-z[1]).max());z=nz
            if er<1e-10:break
        return z
    def back(c,t,X,k=2):
        x,y=X;hh=t/k
        for _ in range(k):
            a=vel(c,x,y);b=vel(c,x-hh/2*a[0],y-hh/2*a[1]);x,y=x-hh*b[0],y-hh*b[1]
        return x,y
    def expm2(L,t):
        # trace-free 2x2: L^2 = -det I
        d=(-(L[:,0,0]*L[:,1,1]-L[:,0,1]*L[:,1,0])).astype(complex);s=np.sqrt(d)*t;ch=np.cosh(s).real;sh=np.where(abs(s)<1e-9,t,t*np.sinh(s)/np.where(abs(s)<1e-9,1,s)).real
        return ch[:,None,None]*np.eye(2)+sh[:,None,None]*L
    c0=np.zeros(m*m);read0=lambda X:(0*X[0],0*X[0]);t=0.;rec=[];tic=time.time();one=var=='one';T1=(1-e)*dt;T2=dt if one else e*dt
    ke=lambda W:rho/2*(QW*(W[0]**2+W[1]**2)).sum();c2=psib.copy();c1=psib.copy();Q=(QX,QY)
    for s in range(int(round(T/dt))):
        if not one:
            x1,y1,Fm=px,py,F
            for p in range(int(passes)):
                u=vel(c1,x1,y1) if p or s else (0*px,0*py)
                x1,y1=px+T1/2*u[0],py+T1/2*u[1]
                if p or s: L=Lof(c1,x1,y1);Fm=np.linalg.solve(np.eye(2)-T1/2*L,F)
                uq=vel(c1,*Q) if p or s else (0*QX,0*QX);W1=read0((QX-T1/2*uq[0],QY-T1/2*uq[1]))
                c1=solve(T1/2,W1,x1,y1,Fm,F,T1/2,0)
            L=Lof(c1,x1,y1);V=L@Fm;Fa=F+T1*V;u=vel(c1,x1,y1);pax,pay=px+T1*u[0],py+T1*u[1]
            def read1(Y,cc=c1.copy(),r0=read0):
                z=inv(cc,T1/2,Y);a=vel(cc,*z);b=r0((z[0]-T1/2*a[0],z[1]-T1/2*a[1]));return 2*a[0]-b[0],2*a[1]-b[1]
        else: Fa,pax,pay,read1=F,px,py,read0
        if s==0: c2=c1.copy()
        for p in range(int(passes)):
            if var=='mid':
                if p==0: x2,y2=pax,pay
                u=vel(c2,x2,y2);x2,y2=pax+T2/2*u[0],pay+T2/2*u[1];L=Lof(c2,x2,y2);Fm=np.linalg.solve(np.eye(2)-T2/2*L,Fa)
                uq=vel(c2,*Q);W2=read1((QX-T2/2*uq[0],QY-T2/2*uq[1]));c2=solve(T2,W2,x2,y2,Fm,Fa,T2/2,G*T2)     # H = G/2: 2*T2*H
            else:
                if p==0: x2,y2=pax,pay
                u=vel(c2,x2,y2);x2,y2=pax+T2*u[0],pay+T2*u[1];L=Lof(c2,x2,y2);F2=expm2(L,T2)@Fa
                W2=read1(back(c2,T2,Q));c2=solve(T2,W2,x2,y2,F2,Fa,T2,0)       # everything read at the end
        L=Lof(c2,x2,y2);u=vel(c2,x2,y2)
        if var=='mid':
            F=Fa+T2*L@Fm;px,py=pax+T2*u[0],pay+T2*u[1]
            def read0(Y,cc=c2.copy()): z=inv(cc,T2/2,Y);return vel(cc,*z)
        else:
            F=expm2(L,T2)@Fa;px,py=pax+T2*u[0],pay+T2*u[1]
            def read0(Y,cc=c2.copy()): return vel(cc,*Y)
        t+=dt;u2=vel(c2,*Q);A=pw.sum();det=np.linalg.det(F);El=G/2*(pw*((F**2).sum((1,2))-2)).sum()
        rec.append([t,(pw*px).sum()/A,(pw*py).sum()/A,El,ke(u2),(pw*det).sum()/A-1,abs(det-1).max(),py.max(),px.min(),(pw*(F[:,1,0]-F[:,0,1])).sum()/A,(pw*(F[:,0,0]+F[:,1,1])).sum()/A])
        if s%20==0: print(round(t,3),[float('%.5g'%a) for a in rec[-1][1:]],round(time.time()-tic),flush=True);json.dump(dict(rec=rec,Np=Np),open(out,'w'))
        if not np.isfinite(rec[-1]).all(): break
    json.dump(dict(rec=rec,Np=Np),open(out,'w'))
if __name__=='__main__':
    k=dict(a.split('=') for a in sys.argv[2:]);k={a:(v if a=='var' else float(v)) for a,v in k.items()};main(sys.argv[1],**k)
