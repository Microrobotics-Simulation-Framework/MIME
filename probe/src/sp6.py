"""As sp5.py, but the source flows know no wall: they are solved in a room 2.2 times larger, then a lift takes their value and slope off the true wall.
Lists: b smooth lattice field x (wall distance)^2; v, s volume and spin sources, region x lattice; R three rigid motions a soft body, by its share; w film powers W^2 K^p x lattice in the fluid; o draft L's weighted lists."""
import sys,time,os,numpy as np
import sp5,sx,tr,cases
from cases import *
from sp5 import Mesh,lattice,grab
c=1/32; NG=int(os.environ.get("NG",14)); PP=int(os.environ.get("P",8)); BIG=2.2
class Big(Mesh):
    def coef(s,src,spin):
        """solution vectors of the uniform fluid in the large room"""
        import scipy.sparse as sp, scipy.sparse.linalg as sla
        keep={}; old=sla.splu
        class LU:
            def __init__(q,A): q.lu=old(A)
            def solve(q,b): r=q.lu.solve(b); return r
        L=[None]*(s.lay.max()+1); return s._coef([1.]*len(L),L,src,spin)
    def _coef(s,mu,K,src,spin):
        import scipy.sparse as sp, scipy.sparse.linalg as sla
        nr=src.shape[-1]; nn,ne,m,mp=s.nn,s.ne,s.m,s.mp; b=np.zeros((2*nn+ne*mp,nr)); I,Jj,X=[],[],[]
        for e in range(ne):
            Nx,Ny,w=s.Nx[e],s.Ny[e],s.w[e]; A=Nx.T*w@Nx; B=Ny.T*w@Ny; C=Nx.T*w@Ny; M=np.block([[2*A+B,C.T],[C,2*B+A]]); dv=np.c_[Nx,Ny]; i=np.r_[s.idx[e],s.idx[e]+nn]; wn=w[:,None]
            np.add.at(b,i,np.r_[-Ny.T@(wn*spin[e]),Nx.T@(wn*spin[e])]); j=2*nn+e*mp+np.arange(mp); b[j]-=s.NP.T@(wn*src[e]); R=-(s.NP.T*w@dv); Mp=s.NP.T*w@s.NP
            I+=[np.repeat(i,2*m),np.repeat(j,2*m),np.tile(i,mp),np.repeat(j,mp)]; Jj+=[np.tile(i,2*m),np.tile(i,mp),np.repeat(j,2*m),np.tile(j,mp)]; X+=[M.ravel(),R.ravel(),R.ravel(),(-Mp/1e11).ravel()]
        n=len(b); A_=sp.coo_matrix((np.concatenate(X),(np.concatenate(I),np.concatenate(Jj))),(n,n)).tocsr(); fr=np.ones(n,bool); fr[:nn][s.bd]=0; fr[nn:2*nn][s.bd]=0; q=np.nonzero(fr)[0]; A_=A_[q][:,q].tocsc(); lu=sla.splu(A_); x=lu.solve(b[q])
        for _ in range(2): x+=lu.solve(b[q]-A_@x)
        y=np.zeros((2*nn,nr)); g=q<2*nn; y[q[g]]=x[g]; return y
    def ev(s,E,y):
        U=y[:s.nn][s.idx[E]]; V=y[s.nn:][s.idx[E]]; g=lambda N,a:np.matmul(N,a).reshape(-1,a.shape[-1]); return np.stack([g(s.N0[None],U),g(s.N0[None],V),g(s.Nx[E],U),g(s.Ny[E],U),g(s.Nx[E],V),g(s.Ny[E],V)])
    def rim(s,wl,y,nl,p,R,cx,cy,MM):
        """Fourier data of the stream function on the true wall (outer edge of layer wl): value a_m, radial derivative b_m"""
        es=np.nonzero(s.lay==wl)[0][-nl:]; g=tr.gll(p); qx,qw=np.polynomial.legendre.leggauss(60+int(MM[-1]*.4)); V,_=tr.lag(g,qx); A=0; B=0
        for e in es:
            j=s.idx[e].reshape(p+1,p+1)[-1]; U=V@y[:s.nn][j]; W=V@y[s.nn:][j]; z=s.Zn[j]; zz=V@z; _,D=tr.lag(g,qx); dz=D@z; th=np.angle(zz-cx-1j*cy); dt=(dz/(zz-cx-1j*cy)).imag*qw
            er,et=np.cos(th),np.sin(th); ur=U*er[:,None]+W*et[:,None]; ut=-U*et[:,None]+W*er[:,None]; ph=np.exp(-1j*np.outer(MM,th))*dt/(2*np.pi); sg=1
            A=A+ph@ur; B=B-ph@ut                       # u_r = psi_theta / r, u_t = -psi_r
        a=np.zeros_like(A); n0=MM!=0; a[n0]=A[n0]*R/(1j*MM[n0,None]); return a,B,np.abs(A[~n0]).max()
def rimjet(x,y,cx,cy,R,MM):
    """complex jets of (r/R)^m e^(im th), m>=0, and of the same times (r^2-R^2)/(2R)"""
    z=((x-cx)+1j*(y-cy))/R; P=z[:,None]**MM[None]; P1=np.where(MM>0,MM*z[:,None]**np.maximum(MM-1,0),0)/R; P2=np.where(MM>1,MM*(MM-1.)*z[:,None]**np.maximum(MM-2,0),0)/R**2; H=np.stack([P,P1,1j*P1,P2,1j*P2,-P2]); X,Y=x-cx,y-cy; o=np.ones_like(x); q=np.stack([(X*X+Y*Y-R*R)/2/R,X/R,Y/R,o/R,0*o,o/R])[...,None]; return H,sx.mul(q,H)
def go(tag,sc,ld,truthfn,ns,forms,cut=1e-12):
    t0=time.time(); w=len(sc.cv)-1; cu,sb,tb=grab(truthfn,sc,ld); M=Mesh(cu,sb,tb,PP,NG); sh=M.x.shape; f=np.zeros(sh+(2,1)); p0=np.zeros(sh+(1,))
    for e in range(M.ne): q=ld(M.x[e],M.y[e],M.lay[e]); f[e,:,0,0],f[e,:,1,0],p0[e,:,0]=q; p0[e]*=sc.K[M.lay[e]] is not None
    z=np.zeros(sh+(1,)); _,P=M.stokes(sc.mu,sc.K,f,p0,z,z); T=float(P[0]); Rw=sc.cv[w].a; cx,cy=sc.cv[w].cx,sc.cv[w].cy
    big=lambda t:cx+1j*cy+(cu[-1](t)-cx-1j*cy)*BIG
    B=Big(cu+[big],sb+[np.array([0,.02,.06,.15,.4,1.])],tb,PP,NG); B.Zn=np.zeros(B.nn,complex)
    g=tr.gll(PP); Zs=[]
    for k in range(len(cu)):
        cc=cu+[big]
        for a,b in zip((sb+[np.array([0,.02,.06,.15,.4,1.])])[k][:-1],(sb+[np.array([0,.02,.06,.15,.4,1.])])[k][1:]):
            for u,v in zip(tb[:-1],tb[1:]): q=(a+b)/2+(b-a)/2*g; t=(u+v)/2+(v-u)/2*g; Zs.append((cc[k](t)[None]*(1-q[:,None])+cc[k+1](t)[None]*q[:,None]).ravel())
    B.Zn[B.idx.ravel()]=np.array(Zs).ravel(); ne=M.ne; x,y=M.x.ravel(),M.y.ravel(); kk=np.repeat(M.lay,sh[1]); wt=M.w.ravel(); need=set("".join(forms)); MM=np.arange(0,int(os.environ.get("MM",160))+1)
    for n in ns:
        S0=lattice(n,x,y)[0]; act=lambda m:np.nonzero(np.abs(S0[m]).max(0)>0)[0]; A={r:act(kk==r) for r in range(w+1)}; Aall=np.unique(np.concatenate(list(A.values()))); src=[];spin=[];tag_=[]; gas=[r for r in range(w+1) if sc.K[r] is not None]
        if "v" in need and gas:
            q=np.concatenate([np.where((kk==r)[:,None],S0[:,A[r]],0) for r in gas],1); one=np.isin(kk,gas)*1.; q=q-one[:,None]*(wt@q)/(wt@one); src.append(q); spin.append(0*q); tag_+=["v"]*q.shape[1]
        if "s" in need:
            for r in range(w):
                q=np.where((kk==r)[:,None],S0[:,A[r]],0); src.append(0*q); spin.append(q); tag_+=["s"]*q.shape[1]
        for L in "KG":                                                    # spin sources in the film's fluid, by the film measure (region 1 only)
            if L in need:
                m=kk==1; F=sc.faces(1,x[m],y[m]); I=[sx.inv(j) for _,j in F]; W=sx.inv(sum(I[1:],I[0])); K=sx.mul(sx.mul(I[0],I[1]),W)
                for f_ in ([K[0]] if L=="K" else [K[0]**2*W[1],K[0]**2*W[2]]): q=np.zeros((len(x),len(A[1]))); q[m]=f_[:,None]*S0[m][:,A[1]]; src.append(0*q); spin.append(q); tag_+=[L]*q.shape[1]
        Y=None
        if tag_:
            src,spin,tag_=np.concatenate(src,1),np.concatenate(spin,1),np.array(tag_); d=np.sqrt(wt@(src**2+spin**2)); ok=d>1e-13*d.max(); d=d[ok]; tag_=tag_[ok]; nr=ok.sum(); ex=np.zeros((B.ne-ne,sh[1],nr)); Y=B.coef(np.concatenate([(src[:,ok]/d).reshape(sh+(nr,)),ex]),np.concatenate([(spin[:,ok]/d).reshape(sh+(nr,)),ex])); del src,spin
            am,bm,leak=B.rim(w,Y,len(tb)-1,PP,Rw,cx,cy,MM); tw=np.where(MM>0,2.,1.)[:,None]; c1=tw*am; c2=tw*(bm-MM[:,None]*am/Rw)
        nm=[];H=None;l=0
        for E in np.array_split(np.arange(ne),max(1,ne//10)):
            for r in np.unique(M.lay[E]):
                Q=E[M.lay[E]==r]; z=(Q[:,None]*sh[1]+np.arange(sh[1])).ravel(); X,Yy,wz=x[z],y[z],wt[z]; S=lattice(n,X,Yy); e=lambda j:j[...,None]; D=sc.cv[w].jet(X,Yy,1); F=sc.faces(r,X,Yy); I=[sx.inv(j) for _,j in F]; W=sx.inv(sum(I[1:],I[0])); W2=sx.mul(W,W); U=[]; N=[]; nr_=S.shape[2]; zero=lambda k:np.zeros((6,len(X),k)); share={}
                for (ci,_),i in zip(F,I): share[ci]=share.get(ci,0)+sx.mul(i,W)
                U.append(sx.curl(sx.mul(e(sx.mul(D,D)),S[:,:,Aall]))); N+=["b"]*len(Aall)
                if Y is not None:
                    V=B.ev(Q,Y)
                    if r==w or not os.environ.get('HS'): 
                        q1,q2=rimjet(X,Yy,cx,cy,Rw,MM); lj=np.einsum("jpm,mr->jpr",q1,c1,optimize=True).real+np.einsum("jpm,mr->jpr",q2,c2,optimize=True).real; Hs=share.get(w,share[max(share)]); Hs=sx.cub(Hs) if len(F)>1 and os.environ.get('HS') else 0*Hs+np.r_[1.,np.zeros(5)][:,None]; V=V-sx.curl(sx.mul(e(Hs),lj))
                    U.append(V); N+=list(tag_)
                if "R" in need:
                    for b in range(w):
                        if sc.kind[b]!="s": continue
                        if b==r: q=np.zeros_like(W); q[0]=1.
                        elif abs(b-r)==1: q=sx.cub(share[min(b,r)])
                        else: U.append(zero(3)); N+=["R"]*3; continue
                        ox,oy=X-sc.cv[b].cx,Yy-sc.cv[b].cy; o=np.ones_like(X); u=0*o; U.append(np.stack([sx.curl(sx.mul(q,np.stack(p))) for p in ([oy,u,o,u,u,u],[-ox,-o,u,u,u,u],[-(ox*ox+oy*oy)/2,-ox,-oy,-o,u,-o])],2)); N+=["R"]*3
                if "w" in need or "o" in need:
                    for b in range(w+1):
                        if b<w and "o" in need: U.append(sx.curl(sx.mul(e(W2),S[:,:,A[b]])) if b==r else zero(len(A[b]))); N+=["o"]*len(A[b])
                        if sc.K[b] is not None and "o" in need: U.append(sx.wgrad(e(W),S[:,:,A[b]]) if b==r else zero(len(A[b]))); N+=["o"]*len(A[b])
                        if sc.kind[b]=="f" and b>0 and "w" in need:
                            G=W2
                            for _ in range(2):
                                if b==r: G=sx.mul(G,sx.mul(sx.mul(I[0],I[1]),W)); U.append(sx.curl(sx.mul(e(G),S[:,:,A[b]])))
                                else: U.append(zero(len(A[b])))
                                N+=["w"]*len(A[b])
                U=np.concatenate(U,2); N=np.array(N); dv=U[2]+U[5]; mu=sc.mu[r]; R=[np.sqrt(2*mu)*U[2],np.sqrt(2*mu)*U[5],np.sqrt(mu)*(U[3]+U[4])]
                if sc.K[r] is not None: R.append(np.sqrt(sc.K[r])*dv)
                H=np.zeros((len(N),len(N))) if H is None else H
                for q in R: q=q*np.sqrt(wz)[:,None]; H+=q.T@q
                f=ld(X,Yy,r); l=l+(wz*f[0])@U[0]+(wz*f[1])@U[1]+((wz*f[2])@dv if sc.K[r] is not None else 0)
                nm=N
        out=[]
        for f in forms:
            j=np.nonzero(np.isin(nm,list(f)))[0]; d=np.sqrt(np.diag(H)[j]); q=d>1e-13*d.max(); j,d=j[q],d[q]; ev,Q=np.linalg.eigh(H[np.ix_(j,j)]/d/d[:,None]); a=Q.T@(l[j]/d); r=[]
            for ct in (cut,1e-9): g=ev>ct*ev[-1]; r.append(100*(1-float((a[g]**2/ev[g]).sum())/T))
            out.append(f"{f}: {r[0]:.8g} [{r[1]:.3g}] % ({int(g.sum())}/{len(j)})")
        print(tag,"n",n,"T %.12e"%T,"pts",len(x)," | ".join(out),"%.0fs"%(time.time()-t0),flush=True)
if __name__=="__main__":
    cases.C0=(C0[0]+float(os.environ.get('DX',0)),C0[1]); C0=cases.C0                # whole scene moved against the lattice
    a=sys.argv; k=a[1]; forms=a[-2].split(","); ns=[int(v) for v in a[-1].split(",")]; F=dict(fB=fB,pin0=pin(0),pin1=pin(1),push0=push(0))
    if k=="sheet": go(" ".join(a[1:4]),plate(R0*.7,float(a[2])/2*c,[.02,1.],[1.,None]),F[a[3]],platetruth,ns,forms)
    if k=="ends": go(" ".join(a[1:4]),plate(R0*(1-float(a[3])),float(a[2])/2*c,[.02,1.],[1.,None]),F["pin0"],platetruth,ns,forms)
    if k=="hole": go(" ".join(a[1:3]),sx.Scene([sx.Ell(C0[0]+.071,C0[1]-.033,float(a[2])*c),sx.Ell(*C0,R0)],"fs",[1.,.1],[None,1.]),fB,truth,ns,forms)
    if k in("disc","film"):
        g=float(a[2])*c; q=float(a[3]); vk=None if a[4]=="n" else float(a[4])
        if k=="disc": r=.13; sc=nested([r,R0],[R0-r-g],[q,1.],[vk,None],"sf"); wd=np.sqrt(g*r); L=F[a[5]]
        else: r=.2; R1=.28; t=3*c; sc=nested([r,R1,R1+t,R0],[R1-r-g],[q,1.,q,1.],[None]*4,"sfsf"); wd=np.sqrt(g*r/(1-r/R1)); L=lambda x,y,k:(0*x,(-1.+0*x if k==0 else r*r/((R1+t)**2-R1**2)+0*x if k==2 else 0*x),0*x)
        go(" ".join(a[1:-2]),sc,L,lambda s,l:truth(s,l,(8,),8,.03*wd/r),ns,forms)
    import resource; print("GB %.1f"%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6))
