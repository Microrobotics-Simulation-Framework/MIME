"""Disc (radius R1) in a round room (radius R2). Uncut lattice of cubic splines plus functions carried by each circle.
Stream function; energy a/2 |v|^2 + D:D. Jets: arrays [6,points,...] = value, x, y, xx, xy, yy."""
import numpy as np
from scipy.interpolate import BSpline
R1,R2=1.,3.
def mul(a,b):
    return np.stack([a[0]*b[0],a[1]*b[0]+a[0]*b[1],a[2]*b[0]+a[0]*b[2],a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3],
                     a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4],a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def fun(a,f,g,h):
    return np.stack([f,g*a[1],g*a[2],h*a[1]**2+g*a[3],h*a[1]*a[2]+g*a[4],h*a[2]**2+g*a[5]])
def comp(F,X,Y):
    f,fx,fy,fxx,fxy,fyy=F; r=[f,fx*X[1]+fy*Y[1],fx*X[2]+fy*Y[2]]
    for (i,j,k) in((1,1,3),(1,2,4),(2,2,5)):
        r.append(fxx*X[i]*X[j]+fxy*(X[i]*Y[j]+X[j]*Y[i])+fyy*Y[i]*Y[j]+fx*X[k]+fy*Y[k])
    return np.stack(r)
def con(c,n): z=np.zeros((6,n)); z[0]=c; return z
def poly(a,c):
    p=np.polynomial.Polynomial(c); return fun(a,p(a[0]),p.deriv(1)(a[0]),p.deriv(2)(a[0]) if len(c)>2 else 0*a[0])
def powr(a,p): return fun(a,a[0]**p,p*a[0]**(p-1),p*(p-1)*a[0]**(p-2))
def cut(a,on): return a*on
def spl1(t,j,n):
    b=BSpline.basis_element(np.arange(5.),extrapolate=False); b=b.derivative(n) if n else b
    return np.nan_to_num(b(t-j))
def lattice(X,Y,h,off,nx):
    """all cubic spline products whose support meets the room box; derivs up to third"""
    tx,ty=(X-off[0])/h,(Y-off[1])/h
    Bx=[np.stack([spl1(tx,j,n) for j in nx[0]],1)/h**n for n in range(4)]
    By=[np.stack([spl1(ty,j,n) for j in nx[1]],1)/h**n for n in range(4)]
    def d(p,q): return (Bx[p][:,:,None]*By[q][:,None,:]).reshape(len(X),-1)
    return d
def grade(n,k,beta):
    """n even places of a density half uniform, half peaked (width k) at angle beta; returns angles and weights"""
    s=(np.arange(n)+.5)/n*2*np.pi-np.pi; lo=np.full(n,-np.pi); hi=np.full(n,np.pi)
    F=lambda t:.5*t+np.arctan(np.tan(t/2)/k)
    for _ in range(60):
        m=(lo+hi)/2; g=F(m)<s; lo=np.where(g,m,lo); hi=np.where(g,hi,m)
    t=(lo+hi)/2; dF=.5+.5*k*(1+np.tan(t/2)**2)/(k*k+np.tan(t/2)**2)
    return t+beta,2*np.pi/n/dF
class Ring:
    def __init__(s,c1,c2=(0.,0.),h=1.,delta=1.5,m=1.,npr=3,nth=320,ng=8,nsub=3,off=(.37,.21),form='W',rot=0.,slope=True,ln=2):
        s.c1=np.array(c1,float); s.c2=np.array(c2,float); s.h=h; s.form=form
        dl=delta*h; e=s.c1-s.c2; ec=np.hypot(*e); beta=np.arctan2(e[1],e[0]) if ec>0 else 0.; gap=R2-R1-ec; s.gap=gap
        th,wt=grade(nth,np.sqrt(gap/(gap+1.)),beta)
        E=np.stack([np.cos(th),np.sin(th)])
        b=E.T@e; rho=-b+np.sqrt(b*b-ec*ec+R2*R2)     # ray length to the room wall
        L=lambda dist:(dl**-ln+dist**-ln)**(-1./ln)
        l1=L(R2-np.hypot(*(e[:,None]+R1*E)))
        def out(r):   # d2-lam2 along the ray
            p=e[:,None]+r*E; q=np.hypot(*p); f=p/q*R2-e[:,None]
            return R2-q-L(np.hypot(*f)-R1)
        lo=np.full(nth,R1); hi=rho.copy()     # out>0 inside the open part, <0 in layer 2
        inn=out(lo)>0
        for _ in range(60):
            mm=(lo+hi)/2; g=out(mm)>0; lo=np.where(g,mm,lo); hi=np.where(g,hi,mm)
        r2=np.where(inn,hi,R1); r1=np.minimum(R1+l1,rho)
        br=np.sort(np.stack([np.full(nth,R1),r1,r2,rho]),0)
        gx,gw=np.polynomial.legendre.leggauss(ng); P=[];W=[]
        for k in range(3):
            for i in range(nsub):
                A=br[k]+(br[k+1]-br[k])*i/nsub; D=(br[k+1]-br[k])/nsub
                for x,w in zip(gx,gw):
                    r=A+D*(x+1)/2; P.append(s.c1[:,None]+r*E); W.append(w*D/2*r*wt)
        P=np.concatenate(P,1); s.w=np.concatenate(W); X,Y=P; n=len(X); s.P=P
        one=np.ones(n); jx=np.stack([X,one,0*one,0*one,0*one,0*one]); jy=np.stack([Y,0*one,one,0*one,0*one,0*one])
        F=[];own=[];lift=[];wt_all=con(1.,n);S=[];lab=[]
        for bdy,(c,R,sg) in enumerate(((s.c1,R1,1.),(s.c2,R2,-1.))):
            dx=jx-con(c[0],n); dy=jy-con(c[1],n); r=powr(mul(dx,dx)+mul(dy,dy),.5); ir=powr(r,-1.)
            ex,ey=mul(dx,ir),mul(dy,ir)       # unit radial
            d=sg*(r-con(R,n)); fx,fy=con(c[0],n)+R*ex,con(c[1],n)+R*ey
            oc=s.c2 if bdy==0 else s.c1
            q=powr(mul(fx-con(oc[0],n),fx-con(oc[0],n))+mul(fy-con(oc[1],n),fy-con(oc[1],n)),.5)
            dist=(con(R2,n)-q) if bdy==0 else (q-con(R1,n))
            lam=powr(con(dl**-ln,n)+powr(dist,-float(ln)),-1./ln)
            x=mul(d,powr(lam,-1.)); on=(x[0]<1)
            h0=cut(poly(x,[1,0,-3,2]),on); h1=cut(mul(lam,poly(x,[0,1,-2,1])),on)
            S.append((h0,h1,fx,fy,ex,ey,sg))
            wt_all=mul(wt_all,con(1.,n)-h0)
            if bdy==0:
                z=1. if slope else 0.
                lift=[mul(h0,R*ey)+z*mul(h1,ey),-mul(h0,R*ex)-z*mul(h1,ex),h0*(-R*R/2)-z*R*h1]
                own.append(h0); lab.append('c')
            na=max(4,int(round(2*np.pi*R/(m*h)))); an=np.arctan2(dy[0],dx[0])-rot
            i2=ir[0]**2; aj=np.stack([an,-dy[0]*i2,dx[0]*i2,2*dx[0]*dy[0]*i2**2,(dy[0]**2-dx[0]**2)*i2**2,-2*dx[0]*dy[0]*i2**2])
            t=np.mod(an,2*np.pi)*na/(2*np.pi); sc=na/(2*np.pi); l2=mul(lam,lam)
            for j in range(na):
                v=[sum(spl1(t,j+k*na,o) for k in(-1,0)) for o in range(3)]
                A=mul(l2,fun(aj,v[0],v[1]*sc,v[2]*sc**2))
                for k in range(npr):
                    own.append(mul(A,cut(poly(x,[0]*k+[0,0,1,-2,1]),on))); lab.append((bdy,j,k))
        s.lift=np.stack(lift,2)
        rng=[np.arange(int(np.floor((s.c2[i]-R2-off[i])/h))-3,int(np.floor((s.c2[i]+R2-off[i])/h))+1) for i in(0,1)]
        B=lattice(X,Y,h,off,rng); Bj=np.stack([B(0,0),B(1,0),B(0,1),B(2,0),B(1,1),B(0,2)])
        if form=='W': Bj=mul(wt_all[:,:,None],Bj)
        else:
            for h0,h1,fx,fy,ex,ey,sg in S:
                on=(h0[0]!=0)|(h1[0]!=0); G=lattice(fx[0,on],fy[0,on],h,off,rng); u=lambda j:j[:,on,None]
                f=comp([G(0,0),G(1,0),G(0,1),G(2,0),G(1,1),G(0,2)],u(fx),u(fy))
                gx_=comp([G(1,0),G(2,0),G(1,1),G(3,0),G(2,1),G(1,2)],u(fx),u(fy))
                gy_=comp([G(0,1),G(1,1),G(0,2),G(2,1),G(1,2),G(0,3)],u(fx),u(fy))
                Bj[:,on]-=mul(u(h0),f)+sg*mul(u(h1),mul(u(ex),gx_)+mul(u(ey),gy_))
        s.own=np.stack(own,2); s.B=Bj; s.lab=lab; s.nB=Bj.shape[2]
    def rows(s,J,a):
        r=np.sqrt(s.w)[:,None]
        L=[r*np.sqrt(2.)*J[4],r*(J[5]-J[3])/np.sqrt(2.)]
        if a>0: L+=[r*np.sqrt(a/2)*J[1],r*np.sqrt(a/2)*J[2]]
        return np.concatenate(L)
    def solve(s,a=0.,drop=1e-13,parts='both',full=False,bg=None):
        Z=s.own if parts=='own' else np.concatenate([s.own,s.B],2)
        A=s.rows(Z,a); b=s.rows(s.lift,a)
        if bg is not None: b=np.concatenate([b,s.bg(bg,a)],1)
        n=np.sqrt((A**2).sum(0)); ok=n>1e-140; A=A[:,ok]/n[ok]
        G=A.T@A; ev,V=np.linalg.eigh(G); m=ev>drop*ev[-1]
        c=V[:,m]/ev[m]@(V[:,m].T@(A.T@b)); r=b-A@c; r-=A@(V[:,m]/ev[m]@(V[:,m].T@(A.T@r)))
        s.ev=ev; s.kept=int(m.sum()); s.nf=int(ok.sum()); s.max=np.abs(c).max()
        return 2*r.T@r
def err(R,Rr): return np.linalg.eigvals(np.linalg.solve(Rr,R)).real-1
# reference in bipolar coordinates, own functions of high degree
def ref(gap,a=0.,ne=60,deg=5,kt=8,nt=16):
    """gap at angle beta=0 (disc shifted to +x); returns 3x3 work matrix for x, y, spin about the disc centre"""
    e=R2-R1-gap; lo,hi=1e-9,1e3
    for _ in range(200):
        m=(lo+hi)/2
        if np.sqrt(R2*R2+m*m)-np.sqrt(R1*R1+m*m)>e: lo=m
        else: hi=m
    A=(lo+hi)/2; x1,x2=np.arcsinh(A/R1),np.arcsinh(A/R2)
    k=np.tanh(x2); gx,gw=np.polynomial.legendre.leggauss(8)
    # breaks in eta graded about 0
    s=np.arange(ne+1)/ne*2*np.pi-np.pi; l=np.full(ne+1,-np.pi); u=np.full(ne+1,np.pi)
    for _ in range(60):
        m=(l+u)/2; g=.5*m+np.arctan(np.tan(m/2)/k)<s; l=np.where(g,m,l); u=np.where(g,u,m)
    kn=(l+u)/2; kn[0],kn[-1]=-np.pi,np.pi
    et=(kn[:-1]+(kn[1:]-kn[:-1])*(gx[:,None]+1)/2).T.ravel(); we=((kn[1:]-kn[:-1])*gw[:,None]/2).T.ravel()
    ext=np.concatenate([kn[-deg-1:-1]-2*np.pi,kn,kn[1:deg+1]+2*np.pi])
    N=[]
    for o in range(3):
        M=np.zeros((len(et),ne))
        for j in range(ne+deg):
            b=BSpline(ext[j:j+deg+2],[1.],deg,extrapolate=False) if False else BSpline.basis_element(ext[j:j+deg+2],extrapolate=False)
            b=b.derivative(o) if o else b; M[:,j%ne]+=np.nan_to_num(b(et))
        N.append(M)
    tx,tw=np.polynomial.legendre.leggauss(nt); t=(tx+1)/2; tw=tw/2; H=x1-x2     # xi=x2+t H ; disc at t=1
    T=[]
    for q in range(kt):
        p=np.polynomial.Polynomial([0,0,1,-2,1])*np.polynomial.Legendre.basis(q).convert(kind=np.polynomial.Polynomial)(np.polynomial.Polynomial([-1,2]))
        T.append([p(t),p.deriv(1)(t)/H,p.deriv(2)(t)/H**2])
    T=np.array(T).transpose(1,0,2)
    xi=(x2+t*H)[:,None]; w=xi+1j*et[None]; z=A/np.tanh(w/2); wp=-2*np.sinh(w/2)**2/A; wpp=-np.sinh(w)/A*wp
    W=(tw[:,None]*H*we[None])/np.abs(wp)**2
    def zz(f,fx,fe,fxx,fxe,fee):
        pw=(fx-1j*fe)/2; pww=(fxx-fee-2j*fxe)/4; return pw*wp, pww*wp**2+pw*wpp
    col=[]
    for q in range(kt):
        for j in range(ne):
            f=lambda o,p:T[o,q][:,None]*N[p][:,j][None]
            col.append(zz(f(0,0),f(1,0),f(0,1),f(2,0),f(1,1),f(0,2)))
    h=(3*t**2-2*t**3)[:,None]; hp=((6*t-6*t*t)/H)[:,None]; hpp=((6-12*t)/H**2)[:,None]
    i=np.ones((1,len(et))); col.append(zz(h*i,hp*i,0,hpp*i,0,0))
    zc=A/np.tanh(x1); d=z-zc; Hz,Hzz=zz(h*i,hp*i,0,hpp*i,0,0)
    # lifts: y-yc -> fz=-i/2 ; -(x-xc) -> -1/2 ; -|d|^2/2 -> fz=-conj(d)/2, fzz=0. mirrored: gap here is at -x
    b=[]
    for f,fz in((d.imag,-.5j),(-d.real,-.5),(-np.abs(d)**2/2,-np.conj(d)/2)):
        b.append((h*fz+Hz*f, 2*Hz*fz+Hzz*f))
    def rw(c):
        r=np.sqrt(W); o=[(np.sqrt(8)*r*c[1]).real.ravel(),(np.sqrt(8)*r*c[1]).imag.ravel()]
        if a>0:o+=[(np.sqrt(2*a)*r*c[0]).real.ravel(),(np.sqrt(2*a)*r*c[0]).imag.ravel()]
        return np.concatenate(o)
    M=np.array([rw(c) for c in col]).T; b=np.array([rw(c) for c in b]).T
    n=np.sqrt((M**2).sum(0)); M/=n; Q,_=np.linalg.qr(M); r=b-Q@(Q.T@b); r-=Q@(Q.T@r); R=2*r.T@r
    F=np.diag([-1.,-1.,1.]); return F@R@F    # turn by half a turn: gap to +x
if __name__=='__main__':
    import time
    for g in(.5,.1,.01):
        A=ref(g,ne=40,kt=6); B=ref(g); print(g,'ref self',np.abs(err(A,B)).max()); print(B)
        for h in(1.,.5):
            t=time.time(); r=Ring((R2-R1-g,0.),h=h); R=r.solve(); print(h,'err %',100*np.sort(err(R,B)),r.kept,r.nf,'least %.1e'%r.ev[0],'%.1fs'%(time.time()-t))
            r=Ring((R2-R1-g,0.),h=h,nth=480,ng=10,nsub=4); R=r.solve(); print(h,'  more points',100*np.sort(err(R,B)))
