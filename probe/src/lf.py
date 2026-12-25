"""One lattice stream function through every soft surface, one-sided inner functions, inner scalar, shares and gap powers from soft faces, one net-volume number a pair."""
import sys, json, time, numpy as np, scipy.linalg as sl
from fa import *
import fa, sq
h_sum=lambda L: sum([d.pw(-1) for d in L[1:]],L[0].pw(-1))
WAL=lambda X:[lin(X,1,0,0),lin(X,-1,0,1),lin(X,0,1,0),lin(X,0,-1,1)]
class LS:
    """opt: k inner functions, f shares, digits = powers of 1/gap, b = inner functions only in cells within two of the surface (control), c = plain cut-off net field (control), t = tangential film function"""
    def __init__(s,n,cv,opt="kf123",wt="disc"):
        s.n=n; s.cv=cv; s.opt=opt; s.S=Sp1(n); s.N1=(n+3)**2; s.q=len(cv)==2; s.wt=wt; s.pw=[int(c) for c in opt if c.isdigit()]; s.H=Space.__new__(Space); s.H.cv=cv; s.H.lift=wt
    def names(s):
        nb=len(s.cv); o=s.opt; b=[("out",s.N1)]
        for i in range(nb): b+=[(f"p{i}",s.N1)]+([(f"k{i}",s.N1)] if "k" in o else [])+([(f"f{i}",s.N1)] if "f" in o else [])+([(f"t{i}",s.N1)] if "t" in o else [])
        return b+[(f"l{p}",s.N1) for p in s.pw]+([("q",1)] if s.q else [])
    def wd(s,i,X):
        """zero on the surface, positive on both sides"""
        c=s.cv[i]; ins=c.inside(X[:1])[0]
        if c.disc: x0,y0,R=c.disc; x,y=lin(X,1,0,-x0),lin(X,0,1,-y0); return (x*x+y*y+(-R*R))*((-1 if ins else 1)/(2*R))
        if s.wt=="ell":
            a,b=(c.c[1]+c.c[2]),(c.c[1]-c.c[2]); w=c.c[1]/abs(c.c[1]); a,b=abs(a),abs(b); x,y=lin(X,1,0,-c.cen.real),lin(X,0,1,-c.cen.imag); u,v=(x*w.real+y*w.imag)*(1/a),(y*w.real-x*w.imag)*(1/b); return (u*u+v*v+(-1.))*((-1 if ins else 1)*b/2)
        return kernel_lift(c,X,lambda t:(0*t[...,None],)*3)[0]
    def fields(s,r,X):
        ix,B=spl2(s.S,X); I,Jx=ix//(s.n+3),ix%(s.n+3); cl=(I>1)&(I<s.n+1)&(Jx>1)&(Jx<s.n+1); cw=lambda f:[np.where(cl,a,0) for a in f]; o=s.opt
        out=[("out",ix,cw(vel_psi(B)))]
        if r:
            i=r-1; W=s.wd(i,X).ex(); K=vel_psi(W*W*B)
            if "b" in o:       # control: only functions whose support comes within reach of the surface
                Z=s.cv[i].Z; ci,cj=np.floor(Z.real*s.n).astype(int),np.floor(Z.imag*s.n).astype(int); m=np.zeros((s.n+3,s.n+3),bool); [m.__setitem__((slice(max(a-1,0),a+5),slice(max(b-1,0),b+5)),True) for a,b in set(zip(ci,cj))]; K=[np.where(m.ravel()[ix],a,0) for a in K]
            if "k" in o: out.append((f"k{i}",ix,K))
            out.append((f"p{i}",ix,Space.gradphi(None,W,B)))
            if "f" in o: out.append((f"f{i}",ix,vel_psi(B)))
            if s.q:
                c=s.cv; sg=3-2*r; z=c[i].cen; a=sg/(2*c[i].area); u0=[a*(X[:,0]-z.real),a*(X[:,1]-z.imag),np.full(len(X),a),0*X[:,0],0*X[:,0],np.full(len(X),a)]
                z=c[1-i].cen; x,y=X[:,0]-z.real,X[:,1]-z.imag; r2=x*x+y*y; f=-sg/(2*np.pi); v=[f*x/r2,f*y/r2,f*(y*y-x*x)/r2**2,-2*f*x*y/r2**2,-2*f*x*y/r2**2,f*(x*x-y*y)/r2**2]
                out.append(("q",None,[(p+q)[:,None] for p,q in zip(u0,v)]))
            return out
        wal=WAL(X); ds=[s.wd(i,X) for i in range(len(s.cv))]; Pw=h_sum(wal); Pb=[d.pw(-1) for d in ds]; P=sum(Pb,Pw); W=P.pw(-1)
        for i in range(len(ds)):
            if "f" in o: h=Pb[i]*W; h2=h*h; out.append((f"f{i}",ix,vel_psi((h2*3+h2*h*(-2)).ex()*B)))
            if "t" in o: h=Pb[i]*W; out.append((f"t{i}",ix,vel_psi((h*h*W).ex()*B)))
        if s.pw:
            M=Pw*sum(Pb[1:],Pb[0])+(Pb[0]*Pb[1] if len(Pb)>1 else 0.); K=M*W; F=W*W
            for p in range(1,max(s.pw)+1):
                F=F*K
                if p in s.pw: out.append((f"l{p}",ix,vel_psi(F.ex()*B)))
        if s.q:
            pr_=lambda Y: Space.pair(s.H,Y); iv=lambda L: sum([(d*d).pw(-1) for d in L[1:]],(L[0]*L[0]).pw(-1))
            if "c" in o: t=iv(wal).pw(-.5)*20.; tt=J(*[np.where(t.a[0]<1,a,b) for a,b in zip((t*t*3+t*t*t*(-2)).a,(1.,0,0,0,0,0))]); Pq=tt*pr_(X)
            else: dw,V,Hh=box_lift(X,pr_); t=dw*(dw+iv(ds).pw(-.5)).pw(-1); t2=t*t; u=-t+1; Pq=pr_(X)-(t2*(-3)+t2*t*2+1)*V-u*u*Hh
            out.append(("q",None,vel_psi(Pq.ex())))
        return out
def lform(cv,n,opt,wt,S,mu,rdt,pin,f,ng=6,ngc=10,eig=False,xl=(),yl=(),uold=None):
    s=LS(n,cv,opt,wt); Q=quad(n,cv,ng,ngc,xl=xl,yl=yl); y,r=sq.solve(s,Q,mu,S,rdt,f,pin,uold,eig)
    if s.q: r["q"]=float(y[-1])
    return s,y,r,Q
