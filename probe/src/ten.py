"""Straight surfaces: layouts W (two materials share a surface that ends on walls), Y (three materials meet at a point), G (thin gas layer under a fluid)."""
import sys, json, time, numpy as np
from fa import *; import fa, sem
fB=lambda X,r: np.c_[np.sin(3*X[:,1])+X[:,0]**2, 2*np.cos(4*X[:,0]*X[:,1])*X[:,0]]
HARM=False
class Seg:
    """1-D clamped cubic splines on [a, b]: value and slope zero at both ends (lo=2) or value only (lo=1)"""
    def __init__(s,a,b,n): s.a=a; s.L=b-a; s.k=max(2,int(np.ceil(s.L*n))); s.S=Sp1(s.k)
    def ev(s,x,lo):
        u=(x-s.a)/s.L; ok=(u>=0)&(u<=1); i,f,f1,f2=s.S.ev(np.clip(u,0,1)); o=[np.zeros((len(x),s.k+3)) for _ in range(3)]; r=np.arange(len(x))[:,None]
        for q,(g,c) in enumerate(((f,1),(f1,1/s.L),(f2,1/s.L**2))): o[q][r,i[:,None]+np.arange(4)]=g*c*ok[:,None]
        lo=lo if isinstance(lo,tuple) else (lo,lo); return [q[:,lo[0]:s.k+3-lo[1]] for q in o]
    def num(s,lo): lo=lo if isinstance(lo,tuple) else (lo,lo); return s.k+3-lo[0]-lo[1]
class T:
    def __init__(s,lay,n,xc,yc,node=True):
        s.lay=lay; s.n=n; s.S=Sp1(n); s.N1=(n+3)**2; s.xc,s.yc=xc,yc; s.node=node and lay=="Y"
        # surfaces: (axis normal to it, position, along-range)
        s.sf={"W":[(0,xc,0,1)],"G":[(1,yc,0,1)],"Y":[(1,yc,0,xc),(1,yc,xc,1),(0,xc,0,yc)]}[lay]; s.sg=[Seg(a,b,n) for _,_,a,b in s.sf]
        s.hz=[(1,2),(2,1),1] if lay=='Y' else [1]      # the slope data of the two halves of the line through the node keep one slope there
        s.rs={"W":{1:[0],2:[0]},"G":{0:[0],1:[0]},"Y":{0:[0,1],1:[0,2],2:[1,2]}}[lay]
        s.comp={"W":[1,2],"G":[1],"Y":[1,2]}[lay]; s.q=lay!="G"
    def region(s,X):
        if s.lay=="W": return np.where(X[:,0]<s.xc,1,2)
        if s.lay=="G": return np.where(X[:,1]<s.yc,1,0)
        return np.where(X[:,1]>s.yc,0,np.where(X[:,0]<s.xc,1,2))
    def names(s):
        b=[(f"in{r}",s.N1) for r in s.rs]+[(f"p{r}",s.N1) for r in s.comp]
        for i,g in enumerate(s.sg): b+=[(f"g{i}",g.num(2)),(f"h{i}",g.num(s.hz[i]))]
        return b+([("v",4)] if s.node else [])+([("q",1)] if s.q else [])
    def quad(s,n,ng,extra=()):
        xl,yl=([s.xc],[]) if s.lay=="W" else ([],[s.yc]) if s.lay=="G" else ([s.xc],[s.yc])
        gl=lambda c: [c+e*.3**k/n for c in np.r_[c,0,1] for e in (-1,1) for k in range(1,7)]
        Q=quad(n,[],ng,ng,np.r_[xl,gl(xl)],np.r_[yl,gl(yl)])[0]; r=s.region(Q); return {k:Q[r==k] for k in s.rs}
    def fields(s,r,X):
        out=[]; ix,B=spl2(s.S,X); I,Jx=ix//(s.n+3),ix%(s.n+3); L,R,D_,U={'W1':(1,0,1,1),'W2':(0,1,1,1),'G0':(1,1,0,1),'G1':(1,1,1,0),'Y0':(1,1,0,1),'Y1':(1,0,1,0),'Y2':(0,1,1,0)}[f'{s.lay}{r}']   # splines are clamped only at the box walls this region has
        cl=((I>1)|(not L))&((I<s.n+1)|(not R))&((Jx>1)|(not D_))&((Jx<s.n+1)|(not U))
        wal=[lin(X,1,0,0),lin(X,-1,0,1),lin(X,0,1,0),lin(X,0,-1,1)]
        P4=wal; wal=[w for w,k in zip(wal,(L,R,D_,U)) if k]     # only the box walls this region has
        iv=lambda L: sum([(d*d).pw(-1) for d in L[1:]],(L[0]*L[0]).pw(-1))
        def dist(i):
            ax,p,_,_=s.sf[i]; sg=np.sign(X[0,ax]-p); return lin(X,sg*(ax==0),sg*(ax==1),-sg*p),sg
        D={}
        for i in s.rs[r]: D[i]=dist(i)
        # the two halves of one straight line count once as a distance
        key={}; [key.setdefault(s.sf[i][:2],i) for i in s.rs[r]]; ds={k:D[i][0] for k,i in key.items()}
        for i in s.rs[r]:
            d,sg=D[i]; ax=s.sf[i][0]; rest=iv(wal+[e for k,e in ds.items() if k!=s.sf[i][:2]]).pw(-.5); t=d*(d+rest).pw(-1); t2=t*t
            bV=(t2*(-3)+t2*t*2+1).ex(); o=-t+1; bH=(o*o*d*sg).ex(); x=X[:,1-ax]
            def jet(e): z=0*e[0]; return J(e[0],z,e[1],z,z,e[2]) if ax==0 else J(e[0],e[1],z,e[2],z,z)
            out+=[(f"g{i}",None,vel_psi(bV*jet(s.sg[i].ev(x,2)))),(f"h{i}",None,vel_psi(bH*jet(s.sg[i].ev(x,s.hz[i]))))]
        W2=iv(list(ds.values())).pw(-1).ex(); out.append((f"in{r}",ix,[np.where(cl,a,0) for a in vel_psi(W2*B)]))
        if r in s.comp: W=(sum([d.pw(-1) for d in wal[1:]+list(ds.values())],wal[0].pw(-1)).pw(-1) if HARM else iv(wal+list(ds.values())).pw(-.5)).ex(); out.append((f"p{r}",ix,Space.gradphi(None,W,B)))
        if s.node:
            a,b=P4[0]*P4[1],P4[2]*P4[3]; P=a*b; P=P*P*(1/(s.xc*(1-s.xc)*s.yc*(1-s.yc))**2); L=[P,P*lin(X,1,0,-s.xc),P*lin(X,0,1,-s.yc),P*lin(X,1,0,-s.xc)*lin(X,0,1,-s.yc)]
            out.append(("v",None,vel_psi(J(*[np.stack([l.a[k] for l in L],1) for k in range(6)]))))
        if s.q:
            x,y=X[:,0],X[:,1]; Z=0*x; H_=1. if s.lay=="W" else s.yc
            if r==0: u=[Z]*6
            else:
                b=6*y*(H_-y)/H_**3; b1=6*(H_-2*y)/H_**3; f,f1=(x/s.xc,1/s.xc) if r==1 else ((1-x)/(1-s.xc),-1/(1-s.xc)); u=[b*f,Z,b*f1,b1*f,Z,Z]
            out.append(("q",None,[a[:,None] for a in u]))
        return out
def truth(lay,xc,yc,S,mu,rdt,pin,f,p,gr=5):
    ge=lambda a,b,ea,eb: np.unique(np.r_[a,b,(a+b)/2,[a+(b-a)/2*.35**k for k in range(1,ea+1)],[b-(b-a)/2*.35**k for k in range(1,eb+1)]])
    if lay=="W": xb=np.r_[ge(0,xc,2,gr),ge(xc,1,gr,2)]; yb=ge(0,1,gr,gr)
    elif lay=="G": m=np.linspace(0,1,9); xb=np.unique(np.r_[m,ge(0,1,gr,gr)]); yb=np.r_[0,yc/2,yc,[yc*3**k for k in range(1,30) if yc*3**k<.3],.5,.75,1]
    else: xb=np.r_[ge(0,xc,3,gr),ge(xc,1,gr,3)]; yb=np.r_[ge(0,yc,3,gr),ge(yc,1,gr,3)]
    xb=np.unique(np.round(xb,14)); yb=np.unique(np.round(yb,14)); g=T(lay,8,xc,yc); el=sem.tensor(xb,yb,lambda x,y:int(g.region(np.array([[x,y]]))[0]))
    m=sem.Sem(el,p); return m.solve(mu,S,rdt,f,pin),m
def form(lay,n,xc,yc,S,mu,rdt,pin,f,node=True,eig=False,ng=8):
    s=T(lay,n,xc,yc,node); Q=s.quad(n,ng); A,b,dg,kp,off,bl=assemble(s,Q,mu,S,rdt,f,pin)
    if s.node is False and False: pass
    for r in s.comp: z=np.zeros(len(b)); z[off[f"p{r}"]:off[f"p{r}"]+s.N1]=1; z*=dg; z/=np.linalg.norm(z); z*=dg; A+=np.outer(z,z)
    y,r=solve(A,b,dg,kp,eig); r["P"]=float(b@y); r["N"]=int(kp.sum()); r["q"]=float(y[-1]) if s.q else 0.
    if eig: e=r.pop("eig"); r["lo"]=float(e[0]); r["hi"]=float(e[-1])
    return r
if __name__=="__main__":
    a=sys.argv; lay=a[1]; yc=float(a[2]); S1,S2,m1,m2=[float(v) for v in a[3].split(",")]; rdt=10.; xc=.47; HARM=len(a)>5 and a[5]=='harm'
    for w in ("fB","pin"):
        f=fB if w=="fB" else None; pin=None if w=="fB" else [None,1.,None] if lay!="G" else [None,lambda X: np.cos(3*X[:,0]),None]
        if lay=="G" and w=="fB": pin=None
        S=[0,S1,S2]; mu=[1.,m1,m2]; R=[truth(lay,xc,yc,S,mu,rdt,pin,f,p)[0] for p in (6,9)]; print("TRUTH",*a[1:4],w,repr(R[1]),"%.1e"%(R[0]/R[1]-1),flush=True)
        for n in [int(x) for x in a[4].split(",")]:
            for node in ((True,False) if lay=="Y" else (True,)):
                t=time.time(); r=form(lay,n,xc,yc,S,mu,rdt,pin,f,node,n<=32); print("ROW",*a[1:4],w,"harm" if HARM else "sq","node" if node else "pinned",n,"err %.3e"%(1-r["P"]/R[1]),json.dumps({k:float("%.4g"%v) for k,v in r.items()}),"%.0fs"%(time.time()-t),flush=True)
