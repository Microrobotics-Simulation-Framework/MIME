"""Facing rule in the plane, written from its page alone (R8AFR). Straight sides are summed in the angle they are
seen under (exact for the weights); arcs by many Gauss pieces, refined about the nearest place."""
import numpy as np
G=np.polynomial.legendre.leggauss
def H(s): return 1-3*s*s+2*s**3
class Opt:
    def __init__(o,p=1,own=False,kern=5,W=np.inf,mode='face'): o.p,o.own,o.kern,o.W,o.mode=p,own,kern,W,mode
def kern(c,o):   # N dA = k(c) dphi  (N = k(c) c / r)
    return c**4*(11-10*c*c)/np.pi if o.kern==5 else c**2*(5-4*c*c)/np.pi   # c^3 kernel, flat face = 1
class Side:
    def __init__(s,p0,p1,g,n=None):          # fluid on the LEFT of p0->p1
        p0,p1=np.array(p0,float),np.array(p1,float); s.p0=p0; s.L=np.hypot(*(p1-p0)); s.T=(p1-p0)/s.L; s.n=np.array([-s.T[1],s.T[0]]); s.g=g
    def pieces(s,x,o,m=24):
        d=x-s.p0; tau=d@s.n; u=d@s.T; ok=tau>0; t=np.where(ok,tau,1.)
        a,b=np.arctan2(-u,t),np.arctan2(s.L-u,t)
        def q(a,b):
            z,w=G(m); ph=(a+b)[:,None]/2+(b-a)[:,None]/2*z; return ph,(b-a)[:,None]/2*w
        ph,w=q(a,b); 
        if np.isfinite(o.W):
            fW=np.arccos(np.clip(t/o.W,0,1)); a1,b1=np.clip(a,-fW,fW),np.clip(b,-fW,fW)
            ph1,w1=q(a1,b1); ph0,w0=q(a,a1); ph2,w2=q(b1,b); ph=np.hstack([ph1,ph0,ph2]); w=np.hstack([w1,w0,w2])
        c=np.maximum(np.cos(ph),0); k=kern(c,o)*w*ok[:,None]
        tt=np.broadcast_to(t[:,None],c.shape); return k/tt**2,tt,tt/np.maximum(c,1e-300),np.broadcast_to(s.n[0],c.shape),np.broadcast_to(s.n[1],c.shape)
class Arc:
    def __init__(s,c,R,a0,a1,g,out=True): s.c=np.array(c,float); s.R,s.a0,s.a1,s.g,s.sg=R,a0,a1,g,(1 if out else -1)
    def pieces(s,x,o,m=10,nb=14):            # graded about the nearest angle, both ways, clipped to the arc
        d=x-s.c; rho=np.hypot(d[:,0],d[:,1]); th=np.arctan2(d[:,1],d[:,0]); mid=(s.a0+s.a1)/2; th=mid+(th-mid+np.pi)%(2*np.pi)-np.pi
        full=abs(s.a1-s.a0-2*np.pi)<1e-12; de=np.maximum(abs(rho-s.R)/s.R,1e-12)
        lim=np.where((rho>s.R),np.arccos(np.clip(s.R/np.maximum(rho,1e-300),-1,1)),np.pi) if s.sg>0 else np.full(len(x),np.pi)
        a,b=(th-lim,th+lim); 
        if not full and s.sg<0: a,b=np.full(len(x),float(s.a0)),np.full(len(x),float(s.a1))
        elif not full: a,b=np.clip(a,s.a0,s.a1),np.clip(b,s.a0,s.a1)
        t0=np.clip(th,a,b); z,w=G(m); P=[];Wt=[]
        for e,sg in ((a,-1),(b,1)):          # th = t0 + sg de sinh(v)
            vm=np.arcsinh(abs(e-t0)/de); ed=np.linspace(0,1,nb+1)
            for i in range(nb):
                v=vm[:,None]*((ed[i]+ed[i+1])/2+(ed[i+1]-ed[i])/2*z); P.append(t0[:,None]+sg*de[:,None]*np.sinh(v)); Wt.append(vm[:,None]*(ed[i+1]-ed[i])/2*w*de[:,None]*np.cosh(v))
        P=np.hstack(P);dl=np.hstack(Wt)*s.R; e0,e1=np.cos(P),np.sin(P)
        rx,ry=d[:,:1]-s.R*e0,d[:,1:]-s.R*e1; r=np.hypot(rx,ry); nx,ny=s.sg*e0,s.sg*e1; tau=nx*rx+ny*ry; ok=tau>0; t=np.where(ok,tau,1.); c=np.where(ok,tau/r,0)
        return np.where(ok,kern(c,o)*c/r*dl/t**2,0),t,r,nx,ny
def measure(x,surf,ng,o):
    """shares [ng,npt], bubble per group [ng,npt], S"""
    x=np.atleast_2d(x); D=[s.pieces(x,o) for s in surf]; w,t,r,nx,ny=(np.hstack([d[i] for d in D]) for i in range(5)); gid=np.concatenate([np.full(d[0].shape[1],s.g) for d,s in zip(D,surf)])
    S=w.sum(1)[:,None]; mu=nx*(w*nx).sum(1)[:,None]+ny*(w*ny).sum(1)[:,None]
    m2=nx*nx*(w*nx*nx).sum(1)[:,None]+2*nx*ny*(w*nx*ny).sum(1)[:,None]+ny*ny*(w*ny*ny).sum(1)[:,None]
    if o.p=='opp':                           # hint, not facing's: only faces that look AT each other oppose (straight sides only)
        sid=np.concatenate([np.full(d[0].shape[1],i) for i,d in enumerate(D)]); M=np.array([w[:,sid==i].sum(1) for i in range(len(surf))]); C=np.array([[max(-(a.n@b.n),0)**3 for b in surf] for a in surf]); B=(C@M).T[:,sid]
    else: B=(S-mu)/2 if o.p==1 else (S-2*mu+m2)/4
    A=S-B if not o.own else (S+2*mu+m2)/4
    B=np.maximum(B,0); A=np.maximum(A,1e-300); q=t*np.sqrt(B); q=q/(1+q); a=np.minimum(r/o.W,1)**4; b=q**4; s=(a+b-a*b)**.25
    sh=w/A*H(s); P=w/A*t*s*(1-s)**2
    return np.array([sh[:,gid==g].sum(1) for g in range(ng)]),np.array([P[:,gid==g].sum(1) for g in range(ng)]),S[:,0]
def jets(f,x,d):
    """f(points)->[k,npt]; value, x, y, xx, xy, yy by central differences with step d per point"""
    n=len(x); st=[(0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)]; X=np.vstack([x+np.outer(d,s) for s in st]); F=f(X); F=F.reshape(F.shape[0],9,n)
    c,e,w,no,so,ne,sw,se,nw=(F[:,i] for i in range(9)); return np.array([c,(e-w)/2/d,(no-so)/2/d,(e-2*c+w)/d**2,(ne+sw-se-nw)/4/d**2,(no-2*c+so)/d**2])  # [6,k,n]
def poly(pts,g):  # closed body, pts listed CLOCKWISE (fluid on the left)
    return [Side(pts[i],pts[(i+1)%len(pts)],g) for i in range(len(pts))]
def graded(a,b,n=26,m=8,lo=1e-7,ratio=None):
    """Gauss points on (a,b) graded to both ends"""
    e=np.geomspace(lo,.5,n); e=np.concatenate([[0],e,1-e[::-1][1:],[1]]); z,w=G(m); X=((e[:-1]+e[1:])/2)[:,None]+((e[1:]-e[:-1])/2)[:,None]*z; Wt=((e[1:]-e[:-1])/2)[:,None]*w
    return a+(b-a)*X.ravel(),(b-a)*Wt.ravel()
def miss(F0,F,wt,truth):
    """least part of the truth's energy that truth - (F0 + free F) keeps. arrays [ncomp,npt] / [k,ncomp,npt]"""
    sw=np.sqrt(wt); b=((truth-F0)*sw).ravel(); E=(truth**2*wt).sum()
    if len(F)==0: return (b@b)/E,None
    A=np.array([(f*sw).ravel() for f in F]).T; sc=np.linalg.norm(A,axis=0); sc[sc==0]=1; A=A/sc; c,_,_,sv=np.linalg.lstsq(A,b,rcond=1e-11); return ((b-A@c)**2).sum()/E,c/sc
