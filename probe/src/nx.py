"""Weighted vector-potential sets in a plane section: solver steps, flow error and lost flows, with and without a gauge.
Scalar levels for the near-gradient copies are given as a list of (cell size, degree); plane case only for those."""
import numpy as np, sys, json, time
from math import comb
AB=[(a,b) for s in range(4) for a in range(s+1) for b in [s-a]]; IX={ab:i for i,ab in enumerate(AB)}
PR=[(IX[p],IX[q],IX[(p[0]+q[0],p[1]+q[1])]) for p in AB for q in AB if sum(p)+sum(q)<=3]
def mul(f,g):
    r=np.zeros((10,)+np.broadcast_shapes(f.shape[1:],g.shape[1:]))
    for i,j,k in PR: r[k]+=f[i]*g[j]
    return r
def comp(f,d):  # d = [g, g', g''/2, g'''/6] at f
    e=f.copy(); e[0]=0; e2=mul(e,e); e3=mul(e2,e); r=d[1]*e+d[2]*e2+d[3]*e3; r[0]+=d[0]; return r
def inv(f): v=1/f[0]; return comp(f,[v,-v**2,v**3,-v**4])
def sqrt(f): v=np.sqrt(f[0]); return comp(f,[v,.5/v,-.125/v**3,1/(16*v**5)])
def D(f,ax):  # derivative jet, exact to order 2
    r=np.zeros_like(f)
    for (a,b),i in IX.items():
        t=(a+1,b) if ax==0 else (a,b+1)
        if t in IX: r[i]=t[ax]*f[IX[t]]
    return r
def var(x,y):
    X=np.zeros((10,len(x)));Y=X.copy();X[0]=x;X[IX[1,0]]=1;Y[0]=y;Y[IX[0,1]]=1;return X,Y
def bump(f):  # flat to 1/4, quintic fall to 3/4
    s=np.sign(f[0]); t=np.clip((abs(f[0])-.25)*2,0,1); c=2*s
    g0=1-t**3*(10-15*t+6*t*t); g1=-30*t**2*(1-t)**2; g2=-(60*t-180*t**2+120*t**3); g3=-(60-360*t+360*t*t)*((t>0)&(t<1))
    return comp(f,[g0,c*g1,c*c*g2/2,c**3*g3/6])
def pw(f,p):
    r=np.zeros_like(f); r[0]=1
    for _ in range(p): r=mul(r,f)
    return r
def smooth(s): return comp(s,[s[0]**2*(3-2*s[0]),6*s[0]*(1-s[0]),3-6*s[0],-2+0*s[0]])

class Geo:
    """walls as jets of distance-like functions; all lengths in cells"""
    def __init__(g,kind,n,gap,sx=0.,sy=0.):
        g.kind,g.n,g.gap=kind,n,gap; g.J=0; g.per=kind in('tilt','curv','tall'); g.bod=[]
        if kind in('tilt','tall'): g.J=n//2; g.H=gap if kind=='tilt' else gap*n
        if not g.per:
            g.rnd=kind[:4]=='ring'; R=RB[0]*n; c=.5*n
            if kind in('one','ring1'): g.bod=[(c+(0 if g.rnd else sx)+.04*n,c+sy,R)]
            else: q=0 if g.rnd else sx; g.bod=[(c-R-gap/2+q,c+sy+.03*n,R),(c+R+gap/2+q,c+sy+.03*n,R)]
            g.o=.137+(sx if g.rnd else 0)
    def b(g,x):
        n=g.n
        if g.kind in('tilt','tall'): return .31+g.J/n*x
        return .31+.08*n*(1+np.sin(2*np.pi*x/n))
    def t(g,x):
        if g.kind in('tilt','tall'): return g.b(x)+g.H
        return g.b(x)+g.gap+.08*g.n*(1-np.cos(2*np.pi*x/g.n+1.))
    def wet(g,x):
        if g.per: return [(g.b(x),g.t(x))]
        lo=g.o; hi=lo+g.n; cut=[]
        for (cx,cy,R) in g.bod:
            if abs(x-cx-lo)<R: s=np.sqrt(R*R-(x-cx-lo)**2); cut.append((cy+lo-s,cy+lo+s))
        out=[];a=lo
        if g.rnd: s=np.sqrt(max((g.n/2)**2-(x-lo-g.n/2)**2,1e-30)); a=lo+g.n/2-s; hi=lo+g.n/2+s
        for p,q in sorted(cut): out.append((a,p)); a=q
        return out+[(a,hi)]
    def dist(g,X,Y):
        """list: outer walls merged first, then bodies"""
        if g.per:
            k=2*np.pi/g.n; x=X[0]; sl=g.J/g.n
            B=sl*X
            B[0]+=.31
            T=B.copy(); T[0]+=g.gap if g.kind!='tall' else g.H
            if g.kind=='curv':
                a=.08*g.n; S=comp(X,[np.sin(k*x),k*np.cos(k*x),-k*k*np.sin(k*x)/2,-k**3*np.cos(k*x)/6])
                C=comp(X,[np.cos(k*x+1),-k*np.sin(k*x+1),-k*k*np.cos(k*x+1)/2,k**3*np.sin(k*x+1)/6])
                B=a*S; B[0]+=.31+a; T=B-a*C; T[0]+=g.gap+a
            return [Y-B,T-Y]
        Z=X.copy();Z[0]-=g.o;V=Y.copy();V[0]-=g.o;N=-Z;N[0]+=g.n;M=-V;M[0]+=g.n
        out=[inv(inv(Z)+inv(N)+inv(V)+inv(M))]
        if g.rnd:
            a=Z.copy();a[0]-=g.n/2;b=V.copy();b[0]-=g.n/2;q=-sqrt(mul(a,a)+mul(b,b));q[0]+=g.n/2;out=[q]
        for cx,cy,R in g.bod:
            a=Z.copy();a[0]-=cx;b=V.copy();b[0]-=cy;r=sqrt(mul(a,a)+mul(b,b));r[0]-=R;out.append(r)
        return out
    def polar(g,i,X,Y):
        cx,cy,R=g.bod[i]; a=X.copy();a[0]-=cx+g.o;b=Y.copy();b[0]-=cy+g.o
        i2=inv(mul(a,a)+mul(b,b)); ir=sqrt(i2); ex,ey=mul(a,ir),mul(b,ir)
        tx,ty=-mul(b,i2),mul(a,i2); th=np.zeros_like(a); th[0]=np.arctan2(b[0],a[0])
        for (p,q),j in IX.items():
            if p>0: th[j]=tx[IX[p-1,q]]/p
            elif q>0: th[j]=ty[IX[p,q-1]]/q
        return ex,ey,th

RB=[.16]
def kindround(g): return (not g.per) and g.rnd
def panels(g,m):
    """quadrature points panel by panel in x"""
    G,Wg=np.polynomial.legendre.leggauss(m); G=(G+1)/2; Wg=Wg/2
    x0,x1=(0.,g.n) if g.per else (g.o,g.o+g.n)
    br=[x0,x1]+[k+.25 for k in range(-1,g.n+2)]+[k+.75 for k in range(-1,g.n+2)]
    tang=[x0,x1] if kindround(g) else []
    for cx,cy,R in g.bod: tang+=[cx+g.o-R,cx+g.o+R]; br.append(cx+g.o)
    xs=np.linspace(x0,x1,4001)[:-1]+1e-9
    f=[[] for _ in range(6)]
    for x in xs:
        w=g.wet(x)
        for i in range(6): f[i].append((w[i//2][i%2] if i//2<len(w) else np.nan))
    for c in f:
        c=np.array(c); q=np.floor((c-.25)*2)
        for i in np.nonzero((q[1:]!=q[:-1])&np.isfinite(c[1:])&np.isfinite(c[:-1])&(abs(c[1:]-c[:-1])<.3))[0]: br.append((xs[i]+xs[i+1])/2)
    br=np.array(sorted([b for b in br+tang if x0<=b<=x1])); br=br[np.r_[True,np.diff(br)>2e-3]]
    for a,b in zip(br[:-1],br[1:]):
        L=b-a; tl=any(abs(a-t)<3e-3 for t in tang); tr=any(abs(b-t)<3e-3 for t in tang)
        if tl and tr: u=a+L*(3*G**2-2*G**3); wu=L*6*G*(1-G)*Wg
        elif tl: u=a+L*G**2; wu=2*L*G*Wg
        elif tr: u=b-L*G**2; wu=2*L*G*Wg
        else: u=a+L*G; wu=L*Wg
        P=[]
        for x,w in zip(u,wu):
            for lo,hi in g.wet(x):
                if hi-lo<1e-12: continue
                k=np.arange(np.floor((lo-.25)*2)+1,np.ceil((hi-.25)*2))*.5+.25
                e=np.r_[lo,k[(k>lo+1e-9)&(k<hi-1e-9)],hi]
                for p,q in zip(e[:-1],e[1:]): P.append(np.c_[np.full(m,x),p+(q-p)*G,w*(q-p)*Wg])
        yield np.concatenate(P)

def polys(p): return [(a,s-a) for s in range(p+1) for a in range(s+1)]
def curlfun(A,k):
    """A: three jets (Ax cos, Ay cos, Az sin) -> three flow jets, exact to order 1"""
    ux=D(A[2],1)+k*A[1]; uy=-k*A[0]-D(A[2],0); uz=D(A[1],0)-D(A[0],1); return ux,uy,uz
def rows(u,k,sw):
    a,b=IX[1,0],IX[0,1]
    if k==0: return np.concatenate([u[2][a]*sw,u[2][b]*sw])
    return np.concatenate([c for f in u for c in (f[a]*sw,f[b]*sw,k*f[0]*sw)])
def vals(u,k,sw): return u[2][0]*sw if k==0 else np.concatenate([f[0]*sw for f in u])

class Set:
    """names of columns found on the fly; mode decides the components"""
    def __init__(s): s.ix={}; 
    def col(s,key): return s.ix.setdefault(key,len(s.ix))

def cells(g,X,Y):
    """lattice cells touching the points, with images folded; yields (i,j), local jets, point mask"""
    x,y=X[0],Y[0]; n=g.n
    for i in range(int(np.floor(x.min()-.75))+1,int(np.ceil(x.max()+.75))):
        mx=abs(x-i)<.75
        if not mx.any(): continue
        for j in range(int(np.floor(y[mx].min()-.75))+1,int(np.ceil(y[mx].max()+.75))):
            m=mx&(abs(y-j)<.75)
            if not m.any(): continue
            a=X[:,m].copy();a[0]-=i;b=Y[:,m].copy();b[0]-=j
            I,JJ=(i,j)
            if g.per: q=i//n; I=i-q*n; JJ=j-q*g.J
            yield (I,JJ),(i,j),a,b,m

def frame(g,mode,X,Y,ds):
    """transverse direction jets for a gauge mode: returns function cell->list of (tag,tx,ty)"""
    one=np.zeros_like(X);one[0]=1;zero=0*one
    if mode=='full': return lambda c:[('x',one,zero),('y',zero,one)]
    if g.per:
        if mode=='V': return lambda c:[('t',one,zero)]
        q=np.hypot(1,g.J/g.n); return lambda c:[('t',one/q,g.J/g.n/q*one)]
    if mode=='ax': return lambda c:[('t',one,zero)]
    P=[g.polar(i,X,Y) for i in range(len(g.bod))]
    if g.rnd or mode=='gth': P=[(D(t[2],1),-D(t[2],0)) for t in P]  # gradient of the angle in place of its unit vector
    if len(P)==1: return lambda c:[('t',-P[0][1],P[0][0])]
    w=[inv(d) for d in ds[1:]]; q=inv(w[0]+w[1]); w=[mul(v,q) for v in w]
    tx=-(mul(w[0],P[0][1])+mul(w[1],P[1][1])); ty=mul(w[0],P[0][0])+mul(w[1],P[1][0])
    mid=((g.bod[0][0]+g.bod[1][0])/2+g.o,g.bod[0][1]+g.o)
    def pick(c):
        dd=[np.hypot(c[0]-b[0]-g.o,c[1]-b[1]-g.o)-b[2] for b in g.bod]
        if mode=='cell': i=int(dd[1]<dd[0]); return [('t',-P[i][1],P[i][0])]
        if mode=='blend': return [('t',tx,ty)]
        if mode=='zone' : both=abs(dd[0]-dd[1])<.12*g.n   # strip of fixed width between the bodies
        if mode=='sad': both=np.hypot(c[0]-mid[0],c[1]-mid[1])<max(1.6,.0*g.n)
        return [('x',one,zero),('y',zero,one)] if both else [('t',tx,ty)]
    return pick
NPH=[.5]; QD=[2]
def nround(g,i): return max(6,int(round(2*np.pi*(g.bod[i][2]+NPH[0]*(g.n/2-g.bod[i][2])))))
def film(g,mode,X,Y,ds):
    """film scalars: list of (tag, coordinate jet, number of cells round, H jet)"""
    s=sum(inv(d) for d in ds)
    if g.per:
        H=smooth(mul(inv(ds[1]),inv(s)))
        if mode in('V','full'): return [('p0',X,g.n,H,g.n)]
        q=np.hypot(1,g.J/g.n); T=(X+g.J/g.n*Y)/q; L=(g.n+g.J**2/g.n)/q; return [('p0',T,L,H,int(round(L)))]
    out=[]
    if mode=='ax':  # one fixed axis: scalars depend on x alone; profiles of the body and of the ceiling
        N=-Y; N[0]+=g.o+g.n; H2=smooth(mul(inv(N),inv(inv(N)+s-inv(ds[0])+inv(Y-np.eye(10)[:,:1]*g.o)))) 
        return [('p0',X,g.n+4,smooth(mul(inv(ds[1]),inv(s))),g.n+4),('p1',X,g.n+4,H2,g.n+4)]
    for i in range(len(g.bod)):
        th=g.polar(i,X,Y)[2]; H=smooth(mul(inv(ds[1+i]),inv(s))); out.append(('p%d'%i,th,2*np.pi,H,nround(g,i)))
    return out

def build(g,k,modes,p=2,ptruth=5,m=8,grads=0,lev=3,LV=None,WR=(),VL=()):
    """compressed columns of every set, inner products exact; truth set 'T'"""
    LV=LV or [(2**l,QD[0]) for l in range(lev)]; LgB=[]
    S={a:Set() for a in modes+['T']}; F={a:Set() for a in range(len(LV))}; blocks={a:[] for a in modes}; XT={a:[] for a in modes}; KT=[]; Mb=[];Ib=[];nT=0; fit={}; Cc={}; Cp={}; Cv={}
    comps=['z'] if k else []
    names=modes+['T']; tot=[]
    for P in panels(g,m):
        x,y,w=P.T; sw=np.sqrt(w); X,Y=var(x,y); ds=g.dist(X,Y); W=inv(sum(inv(d) for d in ds)); W2=mul(W,W); zero=0*W
        cols={a:{} for a in names}; Uv={}
        def add(a,key,A,msk):
            u=curlfun(A,k); r=np.zeros((9 if k else 2)*len(x)); full=np.zeros((3,10,len(x)))
            for c in range(3): full[c][:,msk]=u[c]
            r=rows(full,k,sw); d=cols[a]; q=S[a].col(key); d[q]=d.get(q,0)+r
            if a=='T': Uv[q]=Uv.get(q,0)+vals(full,k,sw)
        fr={a:frame(g,a.split('-')[0],X,Y,ds) for a in modes}
        cl=list(cells(g,X,Y))
        for c,c0,a_,b_,msk in cl:
            wt=mul(bump(a_),bump(b_)); W2w=mul(W2[:,msk],wt); z=zero[:,msk]; Pa=[pw(a_,i) for i in range(ptruth+1)];Pb=[pw(b_,i) for i in range(ptruth+1)]
            for pa,pb in polys(p):
                f=mul(W2w,mul(Pa[pa],Pb[pb]))
                for a in modes:
                    for tag,tx,ty in fr[a](c0): add(a,(tag,c,pa,pb),(mul(f,tx[:,msk]),mul(f,ty[:,msk]),z),msk)
                    if k: add(a,('z',c,pa,pb),(z,z,f),msk)
            if k==0:
                Ww=mul(W[:,msk],wt)
                for pa,pb in polys(ptruth):
                    f=mul(Ww,mul(Pa[pa],Pb[pb])); q=S['T'].col((c,pa,pb)); r=np.zeros((2,len(x))); v=np.zeros(len(x))
                    r[0][msk]=f[IX[1,0]];r[1][msk]=f[IX[0,1]];v[msk]=f[0]; r=(r*sw).ravel(); cols['T'][q]=cols['T'].get(q,0)+r; Uv[q]=Uv.get(q,0)+v*sw
            else:
                for pa,pb in polys(ptruth):
                    f=mul(W2w,mul(Pa[pa],Pb[pb]))
                    for t,A in (('x',(f,z,z)),('y',(z,f,z)),('z',(z,z,f))): add('T',(t,c,pa,pb),A,msk)
        for a in modes:
            if a=='full' or a.endswith('-nophi'): continue
            for tag,T,L,H,nc in film(g,a.split('-')[0],X,Y,ds):
                sc=nc/L; Z=T*sc; Hx,Hy=D(H,0),D(H,1)
                for I in range(int(np.floor(Z[0].min()-.75))+1,int(np.ceil(Z[0].max()+.75))):
                    msk=abs(Z[0]-I)<.75
                    if not msk.any(): continue
                    zl=Z[:,msk].copy(); zl[0]-=I; bw=bump(zl)
                    for q in range(p+2):
                        f=mul(bw,pw(zl,q)); add(a,(tag,(I%nc,),q,0),(-mul(f,Hx[:,msk]),-mul(f,Hy[:,msk]),zero[:,msk]),msk)
        if grads:  # moments for the best local copy of grad(W^3 q)/W^2 in the full set
            WX,WY=D(W,0),D(W,1)
            for l,(h,qd) in enumerate(LV):
                loc=[]; qv=[]
                for I in range(int(np.floor(x.min()/h-.75))+1,int(np.ceil(x.max()/h+.75))):
                    for Jj in range(int(np.floor(y.min()/h-.75))+1,int(np.ceil(y.max()/h+.75))):
                        msk=(abs(x/h-I)<.75)&(abs(y/h-Jj)<.75)
                        if not msk.any(): continue
                        A=X[:,msk]/h;A[0]=A[0]-I;B=Y[:,msk]/h;B[0]=B[0]-Jj; Wm=W[:,msk]; WXm=WX[:,msk]; WYm=WY[:,msk]
                        bb=mul(bump(A),bump(B)); I2,J2=I,Jj
                        if g.per: q=(I*h)//g.n; I2=I-q*g.n//h; J2=Jj-q*g.J//h
                        PA=[pw(A,i) for i in range(qd+1)]; PB=[pw(B,i) for i in range(qd+1)]
                        for pa,pb in polys(qd):
                            q=mul(bb,mul(PA[pa],PB[pb])); vx=np.zeros(len(x)); vy=np.zeros(len(x))
                            vx[msk]=(3*mul(q,WXm)+mul(Wm,D(q,0)))[0]; vy[msk]=(3*mul(q,WYm)+mul(Wm,D(q,1)))[0]
                            loc.append((F[l].col(((I2,J2),pa,pb)),[vx,vy]))
                            if l in VL: v0=np.zeros(len(x)); v0[msk]=q[0]; qv.append(v0)
                Qv=np.array(qv) if l in VL else None
                Vx=np.array([V[0] for _,V in loc]); Vy=np.array([V[1] for _,V in loc]); lc=[q for q,_ in loc]
                if l in WR: ww4=w*W[0]**4; LgB.append((l,lc,(Vx*ww4)@Vx.T+(Vy*ww4)@Vy.T))
                if l==0 and 'full-phi' in modes:  # gradients that trade a film scalar against the rest
                    locp=[]
                    for tag,T,L,H,nc in film(g,'full',X,Y,ds):
                        i=1 if tag=='p0' else 2; i=1 if g.per else 1+int(tag[1]); ib=inv(ds[i]); oth=sum(inv(d) for jj,d in enumerate(ds) if jj!=i); ss=mul(W,ib); cc=mul(W,mul(oth,ib)); c2=mul(cc,cc); e=6*ss; e[0]-=3; e=mul(c2,e); Z=T*(nc/L)
                        for I in range(int(np.floor(Z[0].min()-.75))+1,int(np.ceil(Z[0].max()+.75))):
                            if not (abs(Z[0]-I)<.75).any(): continue
                            zl=Z.copy(); zl[0]-=I; bw=bump(zl)
                            for q in range(p+2):
                                f=mul(bw,pw(zl,q)); V=[30*mul(f,mul(c2,D(ss,ax)))+mul(e,D(f,ax)) for ax in(0,1)]+([-k*mul(e,f)] if k else [])
                                locp.append(((tag,(I%nc,),q,0),[v[0] for v in V]))
                    for c,c0,a_,b_,msk in cl:
                        ph=np.array([a_[0]**pa*b_[0]**pb for pa,pb in polys(p)]); ww=w[msk]*np.maximum(bump(a_)[0]*bump(b_)[0],0)
                        for q,V in locp:
                            v=np.array([(ph*ww)@vv[msk] for vv in V])
                            if np.any(v): Cp[c,q]=Cp.get((c,q),0)+v
                for c,c0,a_,b_,msk in cl:
                    ph=np.array([a_[0]**pa*b_[0]**pb for pa,pb in polys(p)]); ww=w[msk]*np.maximum(bump(a_)[0]*bump(b_)[0],0)
                    if l==0: fit[c]=fit.get(c,0)+(ph*ww)@ph.T
                    phw=ph*ww; ux=phw@Vx[:,msk].T; uy=phw@Vy[:,msk].T
                    for j in np.nonzero(np.any(ux,0)|np.any(uy,0))[0]:
                        kk=(l,c,lc[j]); Cc[kk]=Cc.get(kk,0)+np.array([ux[:,j],uy[:,j]])
                    if l in VL:
                        uq=phw@Qv[:,msk].T
                        for j in np.nonzero(np.any(uq,0))[0]: kk=(l,c,lc[j]); Cv[kk]=Cv.get(kk,0)+uq[:,j]
        kt=list(cols['T']); BT=np.array([cols['T'][q] for q in kt]).T; KT.append((kt,BT.T@BT))
        for a in modes:
            ka=list(cols[a]); B=np.array([cols[a][q] for q in ka]).T; XT[a].append((ka,kt,B.T@BT)); blocks[a].append((ka,np.linalg.qr(B,'r') if B.shape[0]>B.shape[1] else B))
        kv=list(Uv); V=np.array([Uv[q] for q in kv]).T; Mb.append((kv,V.T@V))
        L=g.n; r2=np.random.RandomState(5); fs=[]
        for _ in range(5):
            f=0
            for _ in range(6):
                kx=2*np.pi*r2.randint(0,3)/L; ky=np.pi*r2.randint(0,3)/L; ph=r2.rand()*6.28; amp=r2.randn()
                f=f+amp*np.cos(kx*(x-(g.o if not g.per else 0))+ky*(y-(g.J/g.n*x if g.per else 0))+ph)*sw
            fs.append(f)
        fs=np.array(fs).T
        if k: fs=np.concatenate([fs,np.roll(fs,1,1),np.roll(fs,2,1)])
        Ib.append((kv,V.T@fs,V[:len(x)].T@sw if k==0 else None))
    R={}; nT=len(S['T'].ix); K=np.zeros((nT,nT)); XX={}
    for kt,B in KT: K[np.ix_(kt,kt)]+=B
    for a in modes:
        na=len(S[a].ix); R[a]=np.zeros((0,na)); acc=[]; o=0; XX[a]=np.zeros((na,nT))
        for ka,kt,B in XT[a]: XX[a][np.ix_(ka,kt)]+=B
        for ka,B in blocks[a]:
            q=np.zeros((B.shape[0],na)); q[:,ka]=B; acc.append(q); o+=len(q)
            if o>na: R[a]=np.linalg.qr(np.concatenate([R[a]]+acc),'r'); acc=[]; o=0
        R[a]=np.linalg.qr(np.concatenate([R[a]]+acc),'r'); blocks[a]=XT[a]=None
    nT=len(S['T'].ix); M=np.zeros((nT,nT)); b=np.zeros((nT,5)); one=np.zeros(nT)
    for kv,V in Mb: M[np.ix_(kv,kv)]+=V
    for kv,f,i in Ib:
        b[kv]+=f
        if i is not None: one[kv]+=i
    Tg={}
    if grads:
        tags=['x','y']+(['z'] if k else []); pp=polys(p); inv_={c:np.linalg.pinv(f,rcond=1e-12,hermitian=True) for c,f in fit.items()}
        for md in modes:
            if not md.startswith('full'): continue
            full=S[md].ix; Tg[md]=[]
            if md=='full-phi':
                kp=[q for q in full if q[0][0]=='p']; jp={q:i for i,q in enumerate(kp)}; TP=np.zeros((len(full),len(kp)))
                for q,i in jp.items(): TP[full[q],i]=1
                for (c,q),v in Cp.items():
                    co=v@inv_[c]
                    for t,tag in enumerate(tags):
                        for i,(pa,pb) in enumerate(pp): TP[full[(tag,c,pa,pb)],jp[q]]+=co[t,i]
            for l in range(len(LV)):
                T=np.zeros((len(full),len(F[l].ix))); kq=list(F[l].ix)
                for (ll,c,q),v in Cc.items():
                    if ll!=l: continue
                    co=v@inv_[c]
                    for t,tag in enumerate(tags):
                        for i,(pa,pb) in enumerate(pp): T[full[(tag,c,pa,pb)],q]=co[t,i]
                Tg[md].append((T,kq))
            TV={}
            for l in VL:   # best copies of smooth coarse potentials: weight squared times (level function, 0) and (0, level function)
                Tv=np.zeros((len(full),2*len(F[l].ix)))
                for (ll,c,q),v in Cv.items():
                    if ll!=l: continue
                    co=v@inv_[c]
                    for t,tag in enumerate(tags):
                        for i,(pa,pb) in enumerate(pp): Tv[full[(tag,c,pa,pb)],2*q+t]=co[i]
                TV[l]=Tv
            Tg[md]=dict(lv=Tg[md],TP=TP if md=='full-phi' else None,kp=kp if md=='full-phi' else None,TV=TV)
        Lg={}
        for l,lc,Bk in LgB:
            if l not in Lg: Lg[l]=np.zeros((len(F[l].ix),)*2)
            Lg[l][np.ix_(lc,lc)]+=Bk
        Tg['_L']=Lg
    return S,R,(K,XX),M,b,one,Tg

def basis(R,cut=1e-9):
    s=np.linalg.norm(R,axis=0); s[s==0]=1; U,d,V=np.linalg.svd(R/s,full_matrices=False); r=d>cut*d[0]; return U[:,r],d[r],(V[r].T/s[:,None])
def truth(K,M,b,one,k,cut=1e-11):
    q=np.sqrt(np.diag(K)); q[q==0]=1; e,V=np.linalg.eigh(K/q/q[:,None]); r=e>cut*e[-1]; B=V[:,r]/q[:,None]/np.sqrt(e[r]); z=B.T@b; Mz=B.T@M@B; Mz=(Mz+Mz.T)/2
    if k==0:
        c=B.T@one; c/=np.linalg.norm(c); z-=np.outer(c,c@z); Mz-=np.outer(c,c@Mz); Mz-=np.outer(Mz@c,c); Mz=(Mz+Mz.T)/2
    e,E=np.linalg.eigh(Mz); E=E[:,::-1][:,:60]; nz=np.linalg.norm(z,axis=0); return B@(z/nz),B@E
def group(keys,g):
    d={}
    for i,kk in enumerate(keys): d.setdefault(kk,[]).append(i)
    return d
def precond(R,keys,g,patch,cut=1e-7,coarse=True,p=2,T=None,nglev=None,ngexact=False):
    n=len(keys); M=np.zeros((n,n)); s=np.linalg.norm(R,axis=0); s[s==0]=1
    cellix={}; phi={}
    for i,kk in enumerate(keys): (phi if kk[0][0]=='p' else cellix).setdefault((kk[0],)+kk[1] if kk[0][0]=='p' else kk[1],[]).append(i)
    allc=set(cellix)
    def fold(i,j):
        if g.per: q=i//g.n; return (i-q*g.n,j-q*g.J)
        return (i,j)
    pats=[]
    if '2' in patch:
        for (i,j) in {fold(i-a,j-b) for i,j in allc for a in(0,1) for b in(0,1)}:
            pats.append([q for a in(0,1) for b in(0,1) for q in cellix.get(fold(i+a,j+b),[])])
        if phi:
            nc={}
            for t,I in phi: nc[t]=max(nc.get(t,0),I+1)
            for t,I in phi:pats.append(sum([phi.get((t,(I+a)%nc[t]),[]) for a in(0,1)],[]))
    if 'c' in patch or 'V' in patch:  # columns along the direction field, from wall to wall
        nor='N' in patch
        if g.per:
            q0=np.hypot(1,g.J/g.n) if nor else 1; sl=g.J/g.n if nor else 0; L=(g.n+g.J*sl)/q0; nc=int(round(L))
            pos={c:((c[0]+sl*c[1])/q0*nc/L) for c in allc}
            for I in range(nc):
                pats.append([q for c in allc if abs((pos[c]-I-.5+nc/2)%nc-nc/2)<=1.01 for q in cellix[c]]+[q for a in(0,1) for q in phi.get(('p0',(I+a)%nc),[])])
        else:
            for bi,(cx,cy,Rr) in enumerate(g.bod):
                nc=nround(g,bi); hw=2*np.pi/nc
                for I in range(nc):
                    th0=(I+.5)*hw; pt=[]
                    for c in allc:
                        dx,dy=c[0]-cx-g.o,c[1]-cy-g.o; r=np.hypot(dx,dy); dt=abs((np.arctan2(dy,dx)-th0+np.pi)%(2*np.pi)-np.pi)
                        if dt<hw*1.0+.75/max(r,.75): pt+=cellix[c]
                    pats.append(pt+[q for a in(0,1) for q in phi.get(('p%d'%bi,(I+a)%nc),[])])
    big=0
    for P in pats:
        if not P: continue
        P=np.array(P); big=max(big,len(P)); U,d,V=np.linalg.svd(np.linalg.qr(R[:,P]/s[P],'r')); r=d>cut*d[0]; B=V[r].T/s[P][:,None]/d[r]; M[np.ix_(P,P)]+=B@B.T
    if coarse:
        cc={};nphi={}
        for t,I in phi: nphi[t]=max(nphi.get(t,0),I+1)
        rowsC=[]
        for i,kk in enumerate(keys):
            t,c,a,b=kk
            if t[0]=='p':
                I=c[0]//2; off=c[0]-2*I-.5
                for q in range(4): # (z_c)^q = sum over fine powers
                    if a<=q: rowsC.append((i,(t,I,q,0),comb(q,a)*off**(q-a)))
            else:
                I,Jj=c[0]//2,c[1]//2; ox,oy=c[0]-2*I-.5,c[1]-2*Jj-.5
                for qa,qb in polys(p):
                    if a<=qa and b<=qb: rowsC.append((i,(t,(I,Jj),qa,qb),comb(qa,a)*ox**(qa-a)*comb(qb,b)*oy**(qb-b)))
        for _,q,_ in rowsC: cc.setdefault(q,len(cc))
        E=np.zeros((n,len(cc)))
        for i,q,v in rowsC: E[i,cc[q]]=v
        A=R@E; sc=np.linalg.norm(A,axis=0); sc[sc==0]=1; U,d,V=np.linalg.svd(np.linalg.qr(A/sc,'r')); r=d>cut*d[0]; B=E@(V[r].T/sc[:,None]/d[r]); M+=B@B.T
    if T is not None:
        for l,(Tl,kq) in enumerate(T):
            if ngexact and l>0: break
            if nglev is not None and l>=nglev: break
            if ngexact: PP=[np.arange(len(kq))]
            else:
                h=2**l; cx={}
                for i,(c,a,b) in enumerate(kq): cx.setdefault(c,[]).append(i)
                f2=lambda i,j:((i-(i*h//g.n)*g.n//h,j-(i*h//g.n)*g.J//h) if g.per else (i,j))
                pc={c:v for c,v in cx.items() if isinstance(c[0],str)}; cx={c:v for c,v in cx.items() if c not in pc}; na={}
                for t,A in pc: na[t]=max(na.get(t,0),A+1)
                PP=[np.array([q for a in(0,1) for b in(0,1) for q in cx.get(f2(i+a,j+b),[])]) for i,j in {f2(i-a,j-b) for i,j in cx for a in(0,1) for b in(0,1)}]
                PP+=[np.array(sorted(set(pc.get((t,A),[])+pc.get((t,(A+1)%na[t]),[])))) for t,A in pc]
            RT=R@Tl
            for P in PP:
                if not len(P): continue
                A=RT[:,P]; sc=np.linalg.norm(Tl[:,P],axis=0); sc[sc==0]=1; U,d,V=np.linalg.svd(np.linalg.qr(A/sc,'r'))
                r=d>1e-9*max(d[0],1e-300); B=Tl[:,P]@(V[r].T/sc[:,None]/d[r]); M+=B@B.T
    return M,big
def steps(R,M,Y,U,mx=400):
    out=[]
    for y in Y.T:
        y=U@(U.T@y); c=np.zeros(R.shape[1]); r=y.copy(); g=R.T@r; z=M@g; q=z.copy(); rz=g@z; e0=y@y; it=0
        while it<mx and r@r>1e-8*e0:
            a=R@q; al=rz/(a@a); c+=al*q; r=y-R@c; g=R.T@r; z=M@g; rn=g@z; q=z+rn/rz*q; rz=rn; it+=1
        out.append(it)
    return max(out)
def spectrum(R,M):
    L=np.linalg.qr(R,'r'); e=np.linalg.eigvalsh(L@M@L.T); e=e[e>1e-9*e[-1]]; return [float(e[-1]),float(e[0]),int((e<.1).sum()),int((e<.01).sum())]
def run(kind,n,gap,k,modes,p=2,pt=5,m=8,grads=0,sx=0.,sy=0.,lev=3,spec=True,solve=True,cut=1e-9):
    t=time.time(); g=Geo(kind,n,gap,sx,sy); kk=k*2*np.pi/n
    S,R,(K,XX),M,b,one,Tg=build(g,kk,modes,p,pt,m,grads,lev); ZY,ZE=truth(K,M,b,one,kk); res=[]
    for a in modes:
        U,d,V=basis(R[a],cut); y=(V/d).T@(XX[a]@ZY); err=lambda Z:np.sqrt(np.maximum(1-(((V/d).T@(XX[a]@Z))**2).sum(0),0)); Y=U@y
        ey,ee=err(ZY),err(ZE); keys=list(S[a].ix)
        rec=dict(kind=kind,n=n,gap=gap,k=k,p=p,pt=pt,m=m,sx=sx,sy=sy,rb=RB[0],qd=QD[0],set=a,dof=len(keys),rank=len(d),smin=float(d[-1]/d[0]),err=float(ey.max()),errs=[float(v) for v in ey],
          held40=int((ee[:40]<.1).sum()),held60=int((ee<.1).sum()),mode_worst40=float(ee[:40].max()),mode_med40=float(np.median(ee[:40])),steps={},spec={},patch={})
        if solve:
            todo={'2x2':dict(patch='2')}
            nm='N' if a[0]=='N' else ''
            todo['col']=dict(patch='c'+nm)
            if a in Tg: todo.update({'2x2+ngE':dict(patch='2',T=Tg[a],ngexact=True),'2x2+ng1':dict(patch='2',T=Tg[a],nglev=1),'2x2+ngL':dict(patch='2',T=Tg[a])})
            for q,o in todo.items():
                Mi,big=precond(R[a],keys,g,p=p,**o); rec['steps'][q]=steps(R[a],Mi,Y,U); rec['patch'][q]=big
                if spec: rec['spec'][q]=spectrum(R[a],Mi)
        rec['t']=round(time.time()-t,1); res.append(rec)
    return res
if __name__=='__main__':
    a=dict(s.split('=') for s in sys.argv[1:]); modes=a.pop('modes').split(','); out=a.pop('out','out.jsonl'); kind=a.pop('kind'); ns=[int(v) for v in a.pop('n').split(',')]; gs=[float(v) for v in a.pop('gap').split(',')]
    kw={q:(float(v) if '.' in v else int(v)) for q,v in a.items()}; k=kw.pop('k',0); NPH[0]=kw.pop('nph',.5); RB[0]=kw.pop('rb',.16); QD[0]=kw.pop('qd',2)
    for n in ns:
        for g in gs:
            for r in run(kind,n,g,k,modes,**kw):
                print(json.dumps(r),flush=True); open(out,'a').write(json.dumps(r)+'\n')
