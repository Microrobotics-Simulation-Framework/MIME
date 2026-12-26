"""One lattice stream function through nested closed curves in a round (or square) room, with inner functions, inner scalars, shares and gap powers. Quadratic energy, square-root assembly."""
import sys, numpy as np, scipy.linalg as sl, scipy.sparse as sp
from numpy.polynomial.legendre import leggauss
# jets: arrays (6,...) = f, fx, fy, fxx, fxy, fyy
def mul(a,b): return np.stack([a[0]*b[0],a[1]*b[0]+a[0]*b[1],a[2]*b[0]+a[0]*b[2],a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3],a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4],a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def comp(a,f,g,h): return np.stack([f,g*a[1],g*a[2],h*a[1]**2+g*a[3],h*a[1]*a[2]+g*a[4],h*a[2]**2+g*a[5]])
def inv(a): v=1/a[0]; return comp(a,v,-v*v,2*v**3)
def cub(a): x=a[0]; return comp(a,x*x*(3-2*x),6*x*(1-x),6-12*x)
def curl(q): return np.stack([q[2],-q[1],q[4],q[5],-q[3],-q[4]])       # u, v, ux, uy, vx, vy
def wgrad(w,q): return np.stack([w[0]*q[1],w[0]*q[2],w[1]*q[1]+w[0]*q[3],w[2]*q[1]+w[0]*q[4],w[1]*q[2]+w[0]*q[4],w[2]*q[2]+w[0]*q[5]])
class Ell:
    """closed curve; side(x,y) jet, positive inside for sg=+1"""
    def __init__(s,cx,cy,a,b=None,true=False): s.cx,s.cy,s.a,s.b,s.true=cx,cy,a,b or a,true
    def jet(s,x,y,sg):
        X,Y=x-s.cx,y-s.cy; m=min(s.a,s.b); k=sg*m/2; A,B=1/s.a**2,1/s.b**2
        if s.true and sg<0: r=np.hypot(X,Y); return np.stack([r-s.a,X/r,Y/r,Y*Y/r**3,-X*Y/r**3,X*X/r**3])          # plain distance outside a round body
        if s.a==s.b: r=np.hypot(X,Y); v=sg*(s.a-r)*(s.a+r)/(2*s.a)
        else: v=k*(1-X*X*A-Y*Y*B)
        o=np.ones_like(x); return np.stack([v,-2*k*A*X,-2*k*B*Y,-2*k*A*o,0*o,-2*k*B*o])
    def roots(s,x):
        t=1-((x-s.cx)/s.a)**2; return [] if t<=0 else [s.cy-s.b*np.sqrt(t),s.cy+s.b*np.sqrt(t)]
    def ext(s): return [s.cx-s.a,s.cx+s.a]
class Box:
    def jets(s,x,y):
        o=np.ones_like(x); z=0*o; return [np.stack([x,o,z,z,z,z]),np.stack([1-x,-o,z,z,z,z]),np.stack([y,z,o,z,z,z]),np.stack([1-y,z,-o,z,z,z])]
    def roots(s,x): return [0.,1.]
    def ext(s): return [0.,1.]
def spl(n,x,i):
    t=x*n-i; N=np.stack([(1-t)**3,3*t**3-6*t**2+4,-3*t**3+3*t**2+3*t+1,t**3])/6; D=np.stack([-(1-t)**2/2,1.5*t*t-2*t,-1.5*t*t+t+.5,t*t/2])*n; H=np.stack([1-t,3*t-2,1-3*t,t])*n*n; return N,D,H
class Scene:
    """curves inside to outside, last = room wall. region k is inside curve k and outside curve k-1; kind[k]: 'f' fluid, 's' soft, 'r' rigid (only k=0). K[k] None: keeps volume"""
    def __init__(s,cv,kind,mu,K,q=None): s.cv,s.kind,s.mu,s.K,s.q=cv,kind,mu,K,q
    def faces(s,k,x,y):
        """list of (curve index, jet); wall index = last"""
        o=[]; w=len(s.cv)-1
        if k: o.append((k-1,s.cv[k-1].jet(x,y,-1)))
        if k==w and isinstance(s.cv[w],Box): o+=[(w,j) for j in s.cv[w].jets(x,y)]
        else: o.append((k,s.cv[k].jet(x,y,1)))
        return o
def quad(sc,n,ng,xl=(),yl=()):
    """columns: x cut at lattice lines, extremes and xl; y cut at lattice lines, curves and yl"""
    ex=sorted(e for c in sc.cv for e in c.ext()); lo,hi=sc.cv[-1].ext(); X=np.unique([x for x in list(np.arange(n+1)/n)+ex+list(xl) if lo<=x<=hi]); X=X[np.r_[True,np.diff(X)>1e-14]]
    g,w=leggauss(ng); t,w=(g+1)/2,w/2; P=[]
    for a,b in zip(X[:-1],X[1:]):
        ea,eb=[any(abs(e-z)<1e-13 for e in ex) for z in (a,b)]
        if ea and eb: s,j=t*t*(3-2*t),6*t*(1-t)
        elif ea: s,j=t*t,2*t
        elif eb: s,j=1-(1-t)**2,2*(1-t)
        else: s,j=t,1+0*t
        for x,wx in zip(a+(b-a)*s,(b-a)*j*w):
            R=[c.roots(x) for c in sc.cv]; Y=np.unique(np.r_[np.arange(n+1)/n,[z for r in R for z in r],[z for z in yl]]); L,H=R[-1]; Y=Y[(Y>=L)&(Y<=H)]
            for c,d in zip(Y[:-1],Y[1:]):
                if d-c<1e-15: continue
                m=(c+d)/2; k=0
                while k<len(R)-1 and not (len(R[k]) and R[k][0]<m<R[k][1]): k+=1
                P.append(np.stack([np.full(ng,x),c+(d-c)*t,wx*(d-c)*w,np.full(ng,k),np.full(ng,min(n-1,int((a+b)/2*n))),np.full(ng,min(n-1,int(m*n)))],1))
    return np.concatenate(P)
class Lat:
    def __init__(s,sc,n,opt): s.sc,s.n,s.opt=sc,n,opt; s.N1=(n+3)**2; s.w=len(sc.cv)-1
    def lists(s,k,x,y,S):
        """fields (name, 6 x points x 16) in region k"""
        sc=s.sc; o=s.opt; w=s.w; F=sc.faces(k,x,y); I=[inv(j) for _,j in F]; W=inv(sum(I[1:],I[0])); out=[]; e=lambda j:j[...,None]; kd=sc.kind
        ft=lambda q:curl(mul(e(q),S)); W2=mul(W,W); one=np.zeros_like(W); one[0]=1.
        dw=sc.cv[w].jets(x,y) if isinstance(sc.cv[w],Box) else [sc.cv[w].jet(x,y,1)]; D=inv(sum([inv(j) for j in dw[1:]],inv(dw[0])))
        rig=kd[0]=="r"
        if not rig: out.append(("b",ft(mul(D,D))))
        sh={}
        for (c,_),i in zip(F,I): sh[c]=sh[c]+mul(i,W) if c in sh else mul(i,W)
        if "k" in o and k<w and kd[k]!="r": out.append((f"k{k}",ft(W2)))
        if sc.K[k] is not None: out.append((f"v{k}",wgrad(e(W),S)))
        if "o" in o and sc.K[k] is not None and k<w:                                        # inner scalar's partner: free inner stream function with a single zero weight (not used by default)
            pass
        if len(F)>1 and (kd[k]=="f" or "l" in o):
            M=0
            for a in range(len(F)):
                for b in range(a): M=M+mul(I[a],I[b])
            Kk=mul(M,W); G=W2
            if rig: out.append((f"L{k}0",ft(G)))
            for p in range(1,3):
                G=mul(G,Kk)
                if str(p) in o: out.append((f"L{k}{p}",ft(G)))
        elif rig: out.append((f"L{k}0",ft(W2)))
        if "u" in o and k<=1 and w==1:                                                        # one body that touches the wall at both ends: the fluid above and below as two (needs contact)
            E0=sc.cv[0]; X=x-E0.cx; Y=y-E0.cy; z=0*x
            if k==1: g=np.sign(Y)*one
            else:
                t=1-(X/E0.a)**2; H=comp(np.stack([t,-2*X/E0.a**2,z,z-2/E0.a**2,z,z]),t**-.5,-.5*t**-1.5,.75*t**-2.5); h=mul(np.stack([Y/E0.b,z,z+1/E0.b,z,z,z]),H); v=h[0]; g=comp(h,1.5*v-.5*v**3,1.5-1.5*v*v,-3*v)
            out.append(("u",ft(mul(mul(D,D),g))))
        for c in range(w+1):                                                                  # shares of region c: whole in c, a cubic across its neighbours
            if kd[c]=="r": continue
            if c==k:
                on=[r for r in (c-1,c+1) if 0<=r<=w and s.uses(c,r)]
                if not on: continue
                if c<w: q=one
                else: q=cub(sh[c-1])
            elif abs(c-k)==1 and s.uses(c,k): q=cub(sh[min(c,k)])
            else: continue
            out.append((f"s{c}",ft(q)))
        return out
    def uses(s,c,r):
        """does region c send a share into region r"""
        kd=s.sc.kind; a,b=kd[c],kd[r]
        if b=="r": return False
        return (a=="s" and b=="f" and "f" in s.opt) or (a=="f" and b=="s" and "a" in s.opt) or (a=="s" and b=="s" and "a" in s.opt)
    def extra(s,k,x,y):
        """single columns: rigid motions of region 0, net volume field"""
        sc=s.sc; out=[]
        if sc.kind[0]=="r" and k==1:
            F=sc.faces(1,x,y); I=[inv(j) for _,j in F]; q=cub(mul(I[0],inv(sum(I[1:],I[0])))); X,Y=x-sc.cv[0].cx,y-sc.cv[0].cy; o,z=np.ones_like(x),0*x
            for m,p in (("U",[Y,z,o,z,z,z]),("V",[-X,-o,z,z,z,z]),("R",[-(X*X+Y*Y)/2,-X,-Y,-o,z,-o]),("q3",[o,z,z,z,z,z])): out.append((m,curl(mul(q,np.stack(p)))))
        if sc.q:                                                                              # concentric only: source in region a, sink in region b
            for t,(a,b) in enumerate(sc.q):
                U=0
                for r,sg in ((a,1.),(b,-1.)):
                    R2=sc.cv[r].a; R1=sc.cv[r-1].a if r else 0.; A=np.pi*(R2-R1)*(R2+R1); X,Y=x-sc.cv[r].cx,y-sc.cv[r].cy; r2=X*X+Y*Y
                    if k==r: g=(r2-R1*R1)/(2*r2)/A if R1 else np.full_like(x,.5/A); dg=(R1*R1/(r2*r2)/A)/1. if R1 else 0*x      # u = g X, dg = 2 dg/d(r2)
                    elif k>r: g=1/(2*np.pi*r2); dg=-1/(np.pi*r2*r2)
                    else: g=dg=0*x
                    U=U+sg*np.stack([g*X,g*Y,g+dg*X*X,dg*X*Y,dg*X*Y,g+dg*Y*Y])
                out.append((f"q{t}",U))
        return out
def run(sc,n,opt,load,ng=8,xl=(),yl=(),cut=1e-7,FT=None,eig=False,ret=False):
    L=Lat(sc,n,opt); P=quad(sc,n,ng,xl,yl); key=(P[:,4]*n+P[:,5])*8+P[:,3]; P=P[np.argsort(key,kind="stable")]; key=(P[:,4]*n+P[:,5])*8+P[:,3]; cells=[]; nm={}; N1=L.N1
    def col(a): return nm.setdefault(a,len(nm))
    ls=[]; pend=None
    for g in np.split(np.arange(len(P)),np.nonzero(np.diff(key))[0]+1):
        x,y,w=P[g,0],P[g,1],P[g,2]; k,i,j=(int(P[g[0],c]) for c in (3,4,5))
        if sc.kind[k]=="r": continue
        Nx,Dx,Hx=spl(n,x,i); Ny,Dy,Hy=spl(n,y,j); q=lambda a,b:np.einsum("ap,bp->pab",a,b).reshape(len(x),16); S=np.stack([q(Nx,Ny),q(Dx,Ny),q(Nx,Dy),q(Hx,Ny),q(Dx,Dy),q(Nx,Hy)])
        ix=((i+np.arange(4))[:,None]*(n+3)+j+np.arange(4)[None]).ravel(); F=[]; G=[]
        for a,U in L.lists(k,x,y,S): F.append(U); G.append(col(a)*N1+ix)
        for a,U in L.extra(k,x,y): F.append(U[...,None]); G.append(np.array([-1-"UVRqqqq".index(a[0])-(int(a[1:]) if a[0]=="q" else 0)]))
        U=np.concatenate(F,2); G=np.concatenate(G); mu=sc.mu[k]; sw=np.sqrt(w)[:,None]; dv=U[2]+U[5]; f=load(x,y,k); R=[np.sqrt(2*mu)*sw*U[2],np.sqrt(2*mu)*sw*U[5],np.sqrt(mu)*sw*(U[3]+U[4])]
        if sc.K[k] is not None: R.append(np.sqrt(sc.K[k])*sw*dv)
        l=(w*f[0])@U[0]+(w*f[1])@U[1]+((w*f[2])@dv if sc.K[k] is not None else 0.); R=np.concatenate(R)
        if len(R)>len(G): R=np.linalg.qr(R,mode="r")
        cells.append((G,R)); ls.append(l)
    nl=len(nm); ns=8; tot=nl*N1+ns; fix=lambda G:np.where(G<0,nl*N1-1-G,G); b=np.zeros(tot); byp={}
    for t,((G,R),l) in enumerate(zip(cells,ls)):
        G=fix(G); cells[t]=(G,R); np.add.at(b,G,l); pl=np.where(G>=nl*N1,N1+G,G%N1)
        for q in np.unique(pl): byp.setdefault(q,[]).append((t,np.nonzero(pl==q)[0]))
    if FT is not None: b[nl*N1:nl*N1+3]+=FT
    I,Jc,V,m,nz=[],[],[],0,0
    for q,B in sorted(byp.items()):
        c=np.unique(np.concatenate([cells[t][0][s] for t,s in B])); M=[]
        for t,s in B: a=np.zeros((len(cells[t][1]),len(c))); a[:,np.searchsorted(c,cells[t][0][s])]=cells[t][1][:,s]; M.append(a)
        M=np.concatenate(M); d=np.sqrt((M*M).sum(0)); ok=d>1e-150; c,M,d=c[ok],M[:,ok],d[ok]
        if not len(c): continue
        if len(M)>len(c): M=np.linalg.qr(M/d,mode="r")
        else: M=M/d
        _,s,Vt=np.linalg.svd(M,full_matrices=False); s_=s>cut*s[0]; T=(Vt[s_]/s[s_,None]).T/d[:,None]; r=s_.sum(); I.append(np.repeat(c,r)); Jc.append(np.tile(np.arange(m,m+r),len(c))); V.append(T.ravel()); m+=r; nz+=len(c)
    T=sp.csr_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(Jc))),(tot,m)); A=np.zeros((m,m)); C=[]; pat=np.zeros((m,m),bool)
    for G,R in cells:
        t=T[G]; j=np.unique(t.indices)
        if not len(j): continue
        c=R@t[:,j].toarray(); C.append((j,c)); A[np.ix_(j,j)]+=c.T@c; pat[np.ix_(j,j)]=True
    be=T.T@b
    def Am(x):
        y=np.zeros(m)
        for j,c in C: y[j]+=c.T@(c@x[j])
        return y
    best=None
    for rd in 10.**np.arange(-15,-7):                                                        # smallest shift whose corrected answer has a clean residual
        try: ch=sl.cho_factor(A+rd*np.eye(m),lower=True)
        except np.linalg.LinAlgError: continue
        x=sl.cho_solve(ch,be)
        for _ in range(10): x+=sl.cho_solve(ch,be-Am(x))
        q=np.abs(be-Am(x)).max()/np.abs(be).max()
        if np.isfinite(q) and (best is None or q<best[0]): best=(q,x,rd)
        if q<1e-8: break
    x,rd=best[1:]
    r=dict(P=float(2*be@x-x@Am(x)),res=float(np.abs(be-Am(x)).max()/np.abs(be).max()),N=m,raw=nz,nnz=int((pat.sum()+m)//2),ridge=rd,pts=len(P))
    if eig: ev=sl.eigvalsh(A); r["lo"]=ev[0]/ev[-1]
    y=T@x
    if ret: r.update(y=y,nm=nm,N1=N1,L=L)
    if sc.kind[0]=="r": r["U"]=y[nl*N1:nl*N1+3]
    return r
def grade(c,a,b,f=2.):
    """lines c +- a f^i up to b"""
    o=[c]; 
    while a<b: o+=[c-a,c+a]; a*=f
    return o
