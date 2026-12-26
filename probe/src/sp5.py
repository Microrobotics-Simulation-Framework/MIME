"""Source form: smooth lattice field + flows of a uniform fluid driven by (region) x (lattice) volume and spin sources. Everything summed on the fitted mesh of tr.py."""
import sys,time,numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from numpy.polynomial.legendre import leggauss
from scipy.spatial import cKDTree
import sx,tr
from cases import *
class Mesh:
    def __init__(s,curves,sb,tb,p=8,ng=None):
        g=tr.gll(p); ng=ng or p+3; qx,qw=leggauss(ng); V,D=tr.lag(g,qx); Vp,_=tr.lag(leggauss(p-1)[0],qx); E=[]; lay=[]
        for k in range(len(curves)-1):
            for a,b in zip(sb[k][:-1],sb[k][1:]):
                for c,d in zip(tb[:-1],tb[1:]):
                    q=(a+b)/2+(b-a)/2*g; t=(c+d)/2+(d-c)/2*g; E.append(curves[k](t)[None]*(1-q[:,None])+curves[k+1](t)[None]*q[:,None]); lay.append(k)
        E=np.array(E); s.lay=np.array(lay); s.ne=ne=len(E); s.m=m=(p+1)**2; Z=E.reshape(-1); T=cKDTree(np.c_[Z.real,Z.imag]); pr=T.query_pairs(1e-12,output_type="ndarray")
        G=sp.coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),(len(Z),len(Z))); s.nn,idx=sp.csgraph.connected_components(G,False); s.idx=idx=idx.reshape(ne,m); s.mp=(p-1)**2
        N0=np.kron(V,V); Ns=np.kron(D,V); Nt=np.kron(V,D); s.N0=N0; s.NP=np.kron(Vp,Vp); W=np.kron(qw,qw); z=E.reshape(ne,m); xs,xt=z@Ns.T,z@Nt.T; J=xs.real*xt.imag-xs.imag*xt.real; s.w=W*np.abs(J); zz=z@N0.T; s.x,s.y=zz.real,zz.imag
        s.Nx=(Ns[None]*xt.imag[...,None]-Nt[None]*xs.imag[...,None])/J[...,None]; s.Ny=(-Ns[None]*xt.real[...,None]+Nt[None]*xs.real[...,None])/J[...,None]
        s.bd=np.zeros(s.nn,bool); L=np.nonzero(s.lay==len(curves)-2)[0][-(len(tb)-1):]
        for e in L: s.bd[idx[e].reshape(p+1,p+1)[-1]]=True
    def stokes(s,mu,K,f,p0,src,spin):
        """f (ne,nq,2,nr), p0, src, spin (ne,nq,nr): body force, inner pressure, div u, torque density. returns fields (6, ne, nq, nr) u v ux uy vx vy, and power"""
        nr=src.shape[-1]; nn,ne,m,mp=s.nn,s.ne,s.m,s.mp; b=np.zeros((2*nn+ne*mp,nr)); I,Jj,X=[],[],[]
        for e in range(ne):
            Nx,Ny,w=s.Nx[e],s.Ny[e],s.w[e]; k=s.lay[e]; u=mu[k]; A=Nx.T*w@Nx; B=Ny.T*w@Ny; C=Nx.T*w@Ny; M=np.block([[u*(2*A+B),u*C.T],[u*C,u*(2*B+A)]]); dv=np.c_[Nx,Ny]; KK=K[k]; i=np.r_[s.idx[e],s.idx[e]+nn]; fin=KK is not None
            if fin: M=M+KK*(dv.T*w@dv)
            wn=w[:,None]; b1=(0 if f is None else s.N0.T@(wn*f[e,:,0])+Nx.T@(wn*p0[e]))-Ny.T@(wn*spin[e]); b2=(0 if f is None else s.N0.T@(wn*f[e,:,1])+Ny.T@(wn*p0[e]))+Nx.T@(wn*spin[e]); np.add.at(b,i,np.r_[b1,b2])
            j=2*nn+e*mp+np.arange(mp); I.append(np.repeat(i,2*m)); Jj.append(np.tile(i,2*m)); X.append(M.ravel())
            if fin: I.append(j); Jj.append(j); X.append(np.ones(mp))
            else:
                R=-(s.NP.T*w@dv); Mp=s.NP.T*w@s.NP; b[j]-=s.NP.T@(wn*src[e]); I+=[np.repeat(j,2*m),np.tile(i,mp),np.repeat(j,mp)]; Jj+=[np.tile(i,mp),np.repeat(j,2*m),np.tile(j,mp)]; X+=[R.ravel(),R.ravel(),(-Mp/(1e11*u)).ravel()]
        n=len(b); A_=sp.coo_matrix((np.concatenate(X),(np.concatenate(I),np.concatenate(Jj))),(n,n)).tocsr(); fr=np.ones(n,bool); fr[:nn][s.bd]=0; fr[nn:2*nn][s.bd]=0; q=np.nonzero(fr)[0]; A_=A_[q][:,q].tocsc(); lu=sla.splu(A_); x=lu.solve(b[q])
        for _ in range(2): x+=lu.solve(b[q]-A_@x)
        y=np.zeros((n,nr)); y[q]=x; U=y[:nn][s.idx]; V=y[nn:2*nn][s.idx]; g=lambda N,a:np.einsum("eqm,emr->eqr",N,a,optimize=True); h=lambda a:np.einsum("qm,emr->eqr",s.N0,a,optimize=True)
        return np.stack([h(U),h(V),g(s.Nx,U),g(s.Ny,U),g(s.Nx,V),g(s.Ny,V)]),(b*y).sum(0)
def lattice(n,x,y):
    """jets of all splines at points: (6, npt, N1)"""
    N1=(n+3)**2; o=np.zeros((6,len(x),N1)); i=np.clip((x*n).astype(int),0,n-1); j=np.clip((y*n).astype(int),0,n-1); a=sx.spl(n,x,i); b=sx.spl(n,y,j); r=np.arange(len(x))
    for p in range(4):
        for q in range(4):
            c=(i+p)*(n+3)+j+q
            for t,(d,e) in enumerate(((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))): o[t,r,c]=a[d][p]*b[e][q]
    return o
def solve(M,sc,n,load,forms,T,cut=1e-12):
    k=M.lay[:,None]*np.ones_like(M.x,int); kd=sc.kind; w=len(sc.cv)-1; sh=M.x.shape; R=M.lay
    # region index of layer: layer 0 -> region 0, layer k -> region k
    x,y=M.x.ravel(),M.y.ravel(); kk=k.ravel().astype(int); wt=M.w.ravel(); S=lattice(n,x,y); act=lambda m:np.abs(S[0][m]).max(0)>0 if m.any() else np.zeros(S.shape[2],bool); e=lambda j:j[...,None]; cols=[]; out={}
    D=sc.cv[w].jet(x,y,1); base=sx.curl(sx.mul(e(sx.mul(D,D)),S)); base=base[:,:,act(kk>=0)]
    need=set("".join(f for f in forms)); lists={"b":base}
    geo={}
    for r in range(w+1):
        m=kk==r; F=sc.faces(r,x[m],y[m]); I=[sx.inv(j) for _,j in F]; W=sx.inv(sum(I[1:],I[0])); K=0
        for a in range(len(I)):
            for b in range(a): K=K+sx.mul(I[a],I[b])
        geo[r]=(m,W,sx.mul(K,W) if len(I)>1 else None)
    def full(m,U): 
        o=np.zeros((6,len(x),U.shape[2])); o[:,m]=U; return o
    if "o" in need or "w" in need:                                      # draft L's weighted lists; film powers 'w' in fluid regions between two faces
        A=[];B=[]
        for r in range(w+1):
            m,W,K=geo[r]; a=act(m); Sr=S[:,m][:,:,a]; W2=sx.mul(W,W)
            if r<w: A.append(full(m,sx.curl(sx.mul(e(W2),Sr))))
            if sc.K[r] is not None: A.append(full(m,sx.wgrad(e(W),Sr)))
            if K is not None and kd[r]=="f":
                G=W2
                for _ in range(2): G=sx.mul(G,K); B.append(full(m,sx.curl(sx.mul(e(G),Sr))))
        lists["o"]=np.concatenate(A,2); lists["w"]=np.concatenate(B,2) if B else np.zeros((6,len(x),0))
    src=[];spin=[];tag=[]
    if "v" in need:
        for r in range(w+1):
            if sc.K[r] is not None:
                m=kk==r; a=np.nonzero(act(m))[0]; src.append(np.where(m[:,None],S[0][:,a],0)); 
        if src:
            c=np.concatenate(src,1); g=np.zeros(len(x))
            for r in range(w+1):
                if sc.K[r] is not None: g[kk==r]=1.
            c=c-g[:,None]*(wt@c)/(wt@g); src=[c]; spin=[0*c]; tag+=["v"]*c.shape[1]
    if "s" in need:
        for r in range(w+1):
            if r==w: continue
            m=kk==r; a=np.nonzero(act(m))[0]; q=np.where(m[:,None],S[0][:,a],0); src.append(0*q); spin.append(q); tag+=["s"]*q.shape[1]
    for L in "KG":
        if L in need:
            for r in range(w+1):
                m,W,K=geo[r]
                if K is None or kd[r]!="f" or (r>1 and len(sc.cv)>2): continue
                a=np.nonzero(act(m))[0]
                for f in ([K[0]] if L=="K" else [K[0]**2*W[1],K[0]**2*W[2]]):
                    q=np.zeros((len(x),len(a))); q[m]=f[:,None]*S[0][m][:,a]; src.append(0*q); spin.append(q); tag+=[L]*q.shape[1]
    if tag:
        src=np.concatenate(src,1); spin=np.concatenate(spin,1); tag=np.array(tag); nr=len(tag); d=np.sqrt(wt@(src**2+spin**2)); ok=d>1e-14*d.max(); src,spin,tag,d=src[:,ok]/d[ok],spin[:,ok]/d[ok],tag[ok],d[ok]; nr=len(tag)
        U,_=M.stokes([1.]*len(sc.mu),[None]*len(sc.mu),None,None,src.reshape(sh+(nr,)),spin.reshape(sh+(nr,))); U=U.reshape(6,len(x),nr); del src,spin
        for L in set(tag): lists[L]=U[:,:,tag==L]
    f=load(x,y,None) if False else None; fx,fy,p0=np.zeros(len(x)),np.zeros(len(x)),np.zeros(len(x))
    for r in range(w+1): m=kk==r; q=load(x[m],y[m],r); fx[m],fy[m],p0[m]=q
    mu=np.array(sc.mu)[kk]; Kf=np.array([0. if v is None else v for v in sc.K])[kk]; p0=np.where(Kf>0,p0,0)
    names=[c for c in lists]; at={}; Us=[]; c0=0; S=None
    for c in names: at[c]=np.arange(c0,c0+lists[c].shape[2]); c0+=lists[c].shape[2]
    H=0; l=0
    for q0 in range(0,len(x),1500):
        z=slice(q0,q0+1500); U=np.concatenate([lists[c][:,z] for c in names],2); w1=wt[z]; dv=U[2]+U[5]
        for a,c in ((U[2],2*mu),(U[5],2*mu),(U[3]+U[4],mu),(dv,Kf)): Q=a*np.sqrt(w1*c[z])[:,None]; H=H+Q.T@Q
        l=l+(w1*fx[z])@U[0]+(w1*fy[z])@U[1]+(w1*p0[z])@dv
    for f in forms:
        j=np.concatenate([at[c] for c in f if c in at]); d=np.sqrt(np.diag(H)[j]); g=d>1e-12*d.max(); j,d=j[g],d[g]; ev,Q=np.linalg.eigh(H[np.ix_(j,j)]/d/d[:,None]); g=ev>cut*ev[-1]; a=Q.T@(l[j]/d); out[f]=(1-float((a[g]**2/ev[g]).sum())/T,int(g.sum()),len(j))
    return out
def mesh(curves,sb,tb,p): return Mesh(curves,sb,tb,p)
def grab(fn,*a):
    """the curves and breaks a truth routine would use"""
    keep={}; old=tr.solve
    def spy(c,s,t,mu,K,load,p=8,**k): keep.update(c=c,s=s,t=t); return dict(P=1.)
    tr.solve=spy
    try: fn(*a)
    finally: tr.solve=old
    return keep["c"],keep["s"],keep["t"]
def go(tag,sc,ld,truthfn,ns,forms,p=8):
    t0=time.time(); c,s,t=grab(truthfn,sc,ld); s=[np.unique(np.r_[a]) for a in s]; M=Mesh(c,s,t,p); sh=M.x.shape; f=np.zeros(sh+(2,1)); p0=np.zeros(sh+(1,))
    for e in range(M.ne): q=ld(M.x[e],M.y[e],M.lay[e]); f[e,:,0,0],f[e,:,1,0],p0[e,:,0]=q; p0[e]*=sc.K[M.lay[e]] is not None
    z=np.zeros(sh+(1,)); _,P=M.stokes(sc.mu,sc.K,f,p0,z,z); T=float(P[0])
    for n in ns:
        o=solve(M,sc,n,ld,forms,T); print(tag,"n",n,"T %.6e"%T,"pts",M.x.size," | ".join(f"{k}: {100*v[0]:.3g} % ({v[1]}/{v[2]})" for k,v in o.items()),"%.0fs"%(time.time()-t0),flush=True)
c=1/32
def sheet(th,ld,ns,where="in",forms=("bo","bvs","bv")):
    sc=plate(R0*.7,th/2*c,[.02,1.],[1.,None]) if where=="in" else plate(R0*.7,th/2*c,[1.,.1],[None,1.])
    if where!="in": sc.kind="fs"
    go(f"{'sheet' if where=='in' else 'slot'} {th} {ld}",sc,dict(fB=fB,pin0=pin(0),pin1=pin(1))[ld],platetruth,ns,forms)
def hole(r,ns,forms=("bo","bvs","bv")):
    sc=sx.Scene([sx.Ell(C0[0]+.071,C0[1]-.033,r*c),sx.Ell(*C0,R0)],"fs",[1.,.1],[None,1.]); go(f"hole {r}",sc,fB,truth,ns,forms)
if __name__=="__main__":
    a=sys.argv; ns=[int(v) for v in a[-1].split(",")]
    if a[1]=="sheet": sheet(float(a[2]),a[3],ns)
    if a[1]=="slot": sheet(float(a[2]),a[3],ns,"hole")
    if a[1]=="hole": hole(float(a[2]),ns)
    import cases
    FF=("bs","bsw","bswK","bswKG","bow")
    if a[1]=="film":                                                    # film g cells between soft body and soft shell 3 cells thick, viscosity ratio q
        g=float(a[2])*c; q=float(a[3]); r=.2; R1=.28; t=3*c; sc=nested([r,R1,R1+t,R0],[R1-r-g],[q,1.,q,1.],[None]*4,"sfsf"); wd=np.sqrt(g*r/(1-r/R1))
        ld=lambda x,y,k:(0*x,(-1.+0*x if k==0 else r*r/((R1+t)**2-R1**2)+0*x if k==2 else 0*x),0*x); go(f"film {a[2]} ratio {a[3]}",sc,ld,lambda s,l:truth(s,l,(8,),8,.03*wd/r),ns,FF if len(a)<6 else a[4].split(','),int(__import__('os').environ.get('P',8)))
    if a[1]=="ends":                                                    # sheet of thickness a[2], ends a[3] room radii from the wall
        sc=plate(R0*(1-float(a[3])),float(a[2])/2*c,[.02,1.],[1.,None]); go(f"ends {a[2]} gap {a[3]}",sc,pin(0),platetruth,ns,("bo","bvs"))
    if a[1]=="shift":                                                   # whole scene moved against the lattice
        cases.C0=(C0[0]+float(a[3]),C0[1]+.37*float(a[3])); C0=cases.C0; sheet(float(a[2]),"pin0",ns)
if __name__=="__main__": import resource; print("GB %.1f"%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6))
