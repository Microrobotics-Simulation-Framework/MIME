"""IDEA2 of R5BLKA2, own code (R5ATP). psi = w0 Psi + sum_b [w_b psi_b - d_b (w_b - s_b^2) grad d_b . grad psi_b].  Jets: Taylor coefficients to order 3 in x, y."""
import sys,os,math; import numpy as np, scipy.linalg as sl

IJ=[(i-j,j) for i in range(4) for j in range(i+1)]; IX={q:k for k,q in enumerate(IJ)}
NC=[1,3,6,10]
PR=[[(IX[a],IX[b],IX[a[0]+b[0],a[1]+b[1]]) for a in IJ for b in IJ if sum(a)+sum(b)<=n] for n in range(4)]
class J:
    __array_priority__=100
    def __init__(s,c,n): s.c=c; s.n=n
    v=property(lambda s:s.c[0])
    def __add__(s,o):
        if isinstance(o,J): n=min(s.n,o.n); return J(s.c[:NC[n]]+o.c[:NC[n]],n)
        c=s.c.copy()+0*o; c[0]+=o; return J(c,s.n)
    __radd__=__add__
    def __neg__(s): return J(-s.c,s.n)
    def __sub__(s,o): return s+(-o)
    def __rsub__(s,o): return -s+o
    def __mul__(s,o):
        if not isinstance(o,J): return J(s.c*o,s.n)
        n=min(s.n,o.n); r=np.zeros((NC[n],s.c.shape[1]),np.result_type(s.c,o.c))
        for a,b,c in PR[n]: r[c]+=s.c[a]*o.c[b]
        return J(r,n)
    __rmul__=__mul__
    def f(s,D):  # D = [f, f', f'', f''']
        e=J(s.c.copy(),s.n); e.c[0]=0; r=J(np.zeros_like(s.c),s.n)+D[s.n]/math.factorial(s.n)
        for k in range(s.n-1,-1,-1): r=r*e+D[k]/math.factorial(k)
        return r
    def pw(s,p): u=s.v; return s.f([u**p,p*u**(p-1),p*(p-1)*u**(p-2),p*(p-1)*(p-2)*u**(p-3)])
    def dx(s): return J(np.array([s.c[IX[i+1,j]]*(i+1) for i,j in IJ[:NC[s.n-1]]]),s.n-1)
    def dy(s): return J(np.array([s.c[IX[i,j+1]]*(j+1) for i,j in IJ[:NC[s.n-1]]]),s.n-1)
    def cut(s,n): return J(s.c[:NC[n]],n)
    def sel(s,m): return J(s.c[:,m],s.n)
def xy(x,y):
    a=np.zeros((10,len(x)));a[0]=x;a[1]=1;b=np.zeros((10,len(x)));b[0]=y;b[2]=1; return J(a,3),J(b,3)
def put(mask,A,B):  # A where mask, B elsewhere
    r=np.zeros((A.c.shape[0],len(mask))); r[:,mask]=A.c; r[:,~mask]=B.c; return J(r,A.n)
def facint(a,b,X,Y):  # int ds/r^3 over a segment, smooth off it
    L=np.hypot(*(b-a)); t=(b-a)/L; d=(X-a[0])*(-t[1])+(Y-a[1])*t[0]; s1=(X-a[0])*(-t[0])+(Y-a[1])*(-t[1]); s2=s1+L
    i1=(s1*s1+d*d).pw(-.5); i2=(s2*s2+d*d).pw(-.5); m=s1.v*s2.v>0
    g=lambda k:[q.sel(k) for q in (s1,s2,i1,i2,d)]
    a1,a2,j1,j2,e=g(m); A=(a2*a2-a1*a1)*j1*j2*((a2*j1.pw(-1.)+a1*j2.pw(-1.)).pw(-1.)) if m.any() else J(np.zeros((10,0)),3)
    a1,a2,j1,j2,e=g(~m); B=(a2*j2-a1*j1)*(e*e).pw(-1.) if (~m).any() else J(np.zeros((10,0)),3)
    return put(m,A,B)
def d_smooth(P,X,Y):
    r=None
    for a,b in zip(P,np.roll(P,-1,0)): q=facint(a,b,X,Y); r=q if r is None else r+q
    return (r*.5).pw(-.5)
def d_seg(a,b,X,Y):  # true distance to a segment
    L=np.hypot(*(b-a)); t=(b-a)/L; d=(X-a[0])*(-t[1])+(Y-a[1])*t[0]; s=((X-a[0])*t[0]+(Y-a[1])*t[1]).v; d=d*np.sign(d.v)
    for k,m in ((a,s<0),(b,s>L)):
        if m.any(): q=((X-k[0]).sel(m)*(X-k[0]).sel(m)+(Y-k[1]).sel(m)*(Y-k[1]).sel(m)).pw(.5); d.c[:,m]=q.c
    return d
def d_true(P,X,Y):
    D=[d_seg(a,b,X,Y) for a,b in zip(P,np.roll(P,-1,0))]; k=np.argmin([d.v for d in D],0); r=D[0].c.copy()
    for i,d in enumerate(D): r[:,k==i]=d.c[:,k==i]
    return J(r,3)
def clog(Z): u=Z.v; return Z.f([np.log(u),1/u,-1/u**2,2/u**3])
def theta(sh,X,Y):  # sheet mid-line from sh[0] to sh[1], level only; X, Y jets
    f=lambda p:clog((X-p[0])+(Y-p[1])*1j); q=f(sh[1])-f(sh[0]); return J(q.c.imag/(2*np.pi),q.n)
def share(D,shield,cutD):
    """a_e, shares. D list of distances (order 3)"""
    A=[]
    for k,d in enumerate(D):
        if cutD: z=(1-d*(1/cutD)); on=z.v>0; z=J(z.c*on,3); a=z*z*d.pw(-1.)
        else: a=d.pw(-1.)
        if shield is not None and shield[k] is not None: a=a.cut(2)*shield[k]
        A.append(a)
    a0=1/cutD if cutD else 0.
    S=A[0]
    for a in A[1:]: S=S+a
    S=S+a0; Si=S.pw(-1.); s=[a*Si for a in A]; s0=Si*a0; g=[q*q*(3-2*q) for q in s]; g0=s0*s0*(3-2*s0); T=g0
    for q in g: T=T+q
    T=T.pw(-1.); return s,[(q*T).cut(2) for q in g],(g0*T).cut(2)
def lift(D,s,w,k,cen,X,Y,slope=True):
    d=D[k]; gx,gy=d.dx(),d.dy(); d=d.cut(2); H=d*(w[k]-(s[k]*s[k]).cut(2))
    if slope=='pair':  # part of the rest that is wall
        r=None
        for j,q in enumerate(s):
            if j!=k: r=q if r is None else r+q
        H=H*(r*(1-s[k]).pw(-1.)).cut(2)
    X=X.cut(2)-cen[0]; Y=Y.cut(2)-cen[1]; o=[]
    for p,px,py in ((Y,0.,1.),(-X,-1.,0.),((X*X+Y*Y)*-.5,-X,-Y)):
        q=w[k]*p
        if slope: q=q-H*(gx*px+gy*py)
        o.append(q)
    return o
def spl(x,h,p):  # cubic / quadratic uniform splines on cells floor(x/h): local values, d1, d2, first index
    i=np.floor(x/h).astype(int); t=x/h-i
    if p==2: return i,np.array([.5*(1-t)**2,.5+t-t*t,.5*t*t]),np.array([t-1,1-2*t,t])/h,np.array([0*t+1,0*t-2,0*t+1])/h**2
    u=1-t; return i,np.array([u**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3])/6,np.array([-u*u/2,1.5*t*t-2*t,-1.5*t*t+t+.5,t*t/2])/h,np.array([u,3*t-2,1-3*t,t])/h**2
class Sys:
    """least energy over free functions; dense"""
    def __init__(s,h,p,ext,fields=1):
        s.h=h; s.p=p; s.i0=int(np.floor(ext[0]/h))-0; s.j0=int(np.floor(ext[2]/h)); s.nx=int(np.floor(ext[1]/h))-s.i0+1+p; s.ny=int(np.floor(ext[3]/h))-s.j0+1+p; s.ng=s.nx*s.ny*fields; s.K=None
    def field(s,x,y,w0,th,rot=(1.,0.,0.,0.)):
        c,sn,sx,sy=rot; xl=c*x+sn*y+sx; yl=-sn*x+c*y+sy; p1=s.p+1
        i,a0,a1,a2=spl(xl,s.h,s.p); j,b0,b1,b2=spl(yl,s.h,s.p); t=lambda a,b:(a[:,None]*b[None]).reshape(p1*p1,-1)
        V=t(a0,b0);l=t(a1,b0);m=t(a0,b1);ll=t(a2,b0);lm=t(a1,b1);mm=t(a0,b2)
        x1=c*l-sn*m;y1=sn*l+c*m;xx=c*c*ll-2*c*sn*lm+sn*sn*mm;yy=sn*sn*ll+2*c*sn*lm+c*c*mm;xy_=c*sn*(ll-mm)+(c*c-sn*sn)*lm
        id0=((i-s.i0+np.arange(p1)[:,None])[:,None]*s.ny+(j-s.j0+np.arange(p1)[:,None])[None]).reshape(p1*p1,-1); E=[];I=[]
        for f,W in enumerate([w0]+([w0*th] if isinstance(th,J) else list(th) if th is not None else [])):
            q=W.c; E.append(np.array([q[0]*V,q[1]*V+q[0]*x1,q[2]*V+q[0]*y1,2*q[3]*V+2*q[1]*x1+q[0]*xx,q[4]*V+q[1]*y1+q[2]*x1+q[0]*xy_,2*q[5]*V+2*q[2]*y1+q[0]*yy])); I.append(id0+f*s.nx*s.ny)
        return np.concatenate(E,1),np.concatenate(I)
    def add(s,L,E,I,wt,mass=0.):
        """L (nl,6,n) global functions first; E (6,m,n)"""
        nl=len(L); N=nl+s.ng
        if s.K is None: s.K=np.zeros((N,N)); s.nl=nl
        key=I[0] if len(I) else np.zeros(len(wt),int); od=np.argsort(key,kind='stable'); bd=np.r_[0,np.flatnonzero(np.diff(key[od]))+1,len(od)]
        for u,v in zip(bd[:-1],bd[1:]):
            o=od[u:v]; F=L[:,:,o]
            if len(I): F=np.concatenate([F,E[:,:,o].transpose(1,0,2)]); idx=np.r_[np.arange(nl),nl+I[:,o[0]]]
            else: idx=np.arange(nl)
            r=np.sqrt(wt[o]); B=[(F[:,5]-F[:,3])*r,2*F[:,4]*r]+([F[:,1]*r*mass**.5,F[:,2]*r*mass**.5] if mass else [])
            B=np.concatenate(B,1); s.K[np.ix_(idx,idx)]+=B@B.T
    def solve(s,un,ridge=1e-13):
        """un: indices of prescribed columns"""
        K=s.K; d=np.diag(K).copy(); sc=1/np.sqrt(np.where(d>0,d,1)); K=K*sc*sc[:,None]; fr=[k for k in range(len(K)) if k not in set(un) and d[k]>0]
        A=K[np.ix_(fr,fr)]+ridge*np.eye(len(fr)); B=K[np.ix_(fr,un)]; Y=sl.cho_solve(sl.cho_factor(A),B); R=K[np.ix_(un,un)]-B.T@Y-Y.T@B+Y.T@K[np.ix_(fr,fr)]@Y
        s.C=np.zeros((len(K),len(un))); s.C[un,range(len(un))]=1; s.C[fr]=-Y; s.C=s.C*sc[:,None]/sc[un]; return R/sc[un]/sc[un][:,None]
D6=lambda j:np.array([j.c[0],j.c[1],j.c[2],2*j.c[3],j.c[4],2*j.c[5]])
def run(kind,g,h=1.,th=25.,sh=(.37,.21),p=3,cut=2.,nq=10,cq=1.,small=1e-2,slope=True,field=True,polys=None,ridge=1e-13,G=False):
    import scene, zl
    Cc,S,mv=polys or scene.scene(kind,g); P=[Cc]+list(S); th=math.radians(th); c,s=math.cos(th),math.sin(th); sf=np.array(sh)*h
    gap={'far':.3,'valve':g/2}.get(kind,g); A,_=zl.pieces([zl.rot(q,th,sf) for q in P],h,cq,small*min(gap,h)); xl,yl,W,_=zl.points(A,nq,0.,min(gap,h))
    x=c*(xl-sf[0])-s*(yl-sf[1]); y=s*(xl-sf[0])+c*(yl-sf[1])
    Q=Sys(h,p,(xl.min(),xl.max(),yl.min(),yl.max()),2 if G else 1)
    for u in range(0,len(x),20000):
        X,Y=xy(x[u:u+20000],y[u:u+20000]); D=[d_smooth(q,X,Y) for q in P]; sr,w,w0=share(D,None,cut*h if cut else 0); L=[]
        for k in range(1,len(P)):
            if k-1 in mv: L+=lift(D,sr,w,k,P[k].mean(0),X,Y,slope)
        L+=w[1:]; gg=None
        if G:
            for q in sr: z=(q*(1-q)).cut(2); z=z*z; gg=z if gg is None else gg+z
        E,I=Q.field(X.v,Y.v,w0,[gg] if G else None,(c,s,sf[0],sf[1])) if field else (None,[])
        Q.add(np.array([D6(q) for q in L]),E,I,W[u:u+20000])
    if not field: Q.ng=0
    return Q.solve(list(range(3*len(mv)))),len(W),Q
