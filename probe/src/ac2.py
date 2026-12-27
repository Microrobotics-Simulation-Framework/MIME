"""Anchored chain: small 3-D matrix and solver test. Units: lattice cell = 1; room side n cells.
A = chi a - sum_b psi_b grad H_b ; psi_b(x) = sum_k rho_k(x) [phi_k + line integral of a from y_k to x (along the axes)].
set=anch (new), open (chi a and phi only), closed (psi_b = free lattice scalar)."""
import sys,time,json,numpy as np,scipy.sparse as sp,scipy.linalg as sl
from math import comb
from multiprocessing import Pool
np.seterr(all='ignore')
# ---- jets: last axis 10 = value, d1 d2 d3, 11 22 33 12 13 23
HI=np.array([[4,7,8],[7,5,9],[8,9,6]]); PA=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
def jm(a,b):
    o=np.empty(np.broadcast_shapes(a.shape,b.shape)); a0=a[...,0];b0=b[...,0]
    o[...,0]=a0*b0
    for i in range(3): o[...,1+i]=a0*b[...,1+i]+a[...,1+i]*b0
    for q,(i,j) in enumerate(PA): o[...,4+q]=a0*b[...,4+q]+b0*a[...,4+q]+a[...,1+i]*b[...,1+j]+a[...,1+j]*b[...,1+i]
    return o
def jc(f0,f1,f2,a):
    o=np.empty(a.shape); o[...,0]=f0
    for i in range(3): o[...,1+i]=f1*a[...,1+i]
    for q,(i,j) in enumerate(PA): o[...,4+q]=f1*a[...,4+q]+f2*a[...,1+i]*a[...,1+j]
    return o
def j1(f,ax):  # f (...,3)=value,first,second of a function of one coordinate
    o=np.zeros(f.shape[:-1]+(10,)); o[...,0]=f[...,0];o[...,1+ax]=f[...,1];o[...,4+ax]=f[...,2]; return o
def jrot(a,Q):  # derivatives in xi -> in x = Q xi
    o=np.empty(a.shape);o[...,0]=a[...,0]; o[...,1:4]=a[...,1:4]@Q.T
    H=a[...,4:][...,[[0,3,4],[3,1,5],[4,5,2]]]; H=np.einsum('ia,...ab,jb->...ij',Q,H,Q)
    for q,(i,j) in enumerate(PA): o[...,4+q]=H[...,i,j]
    return o
def bs(p,x):   # cardinal spline of degree p, support [0,p+1]
    if p==0: return ((x>=0)&(x<1)).astype(float)
    return (x*bs(p-1,x)+(p+1-x)*bs(p-1,x-1))/p
def bs3(p,x):
    d1=bs(p-1,x)-bs(p-1,x-1) if p>=1 else 0*x
    d2=bs(p-2,x)-2*bs(p-2,x-1)+bs(p-2,x-2) if p>=2 else 0*x
    return np.stack([bs(p,x),d1,d2],-1)
class G: pass
def setup(o):
    g=G(); g.o=o; n=g.n=o['n']; g.r=o['r']; g.D=float(o['D'])
    rot=o['rot']; c=np.cos;s=np.sin
    Rz=lambda t:np.array([[c(t),-s(t),0],[s(t),c(t),0],[0,0,1.]])
    if rot=='gen':
        ax=np.array([1,2,3.])/14**.5;t=np.radians(35);K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]);g.Q=np.eye(3)+s(t)*K+(1-c(t))*K@K
    else: g.Q=Rz(np.arctan(.5) if float(rot)==26.6 else np.radians(float(rot)))
    g.off=np.array([1.,1.,1.])*float(o['off'])
    u=n/4.; g.plates=[]
    if o['plate']:
        gp=float(o['gap']); g.plates=[(np.array([1.5,1.5,gp])*u,np.array([2.5,2.5,gp+.5])*u)]
    # wall anchors: the room
    q_=o['asp']; nn=n*q_; k=np.arange(-1,nn+2); K=np.stack(np.meshgrid(k,k,k,indexing='ij'),-1).reshape(-1,3)
    F=np.clip(K,0,nn); inside=((F>0)&(F<nn)).all(1); d=np.concatenate([F,nn-F],1).astype(float); m=d.argmin(1)
    Fi=F.copy(); idx=np.arange(len(F)); Fi[idx,m%3]=np.where(m<3,0,nn); F=np.where(inside[:,None],Fi,F)
    uq,inv=np.unique(F,axis=0,return_inverse=True); g.ry=uq/float(q_); g.rmap=inv.reshape(nn+3,nn+3,nn+3)
    g.nr=len(uq); g.py=[]; g.pm=[]; tot=g.nr
    for lo,hi in g.plates:
        L=hi-lo; m=[max(1,int(round(L[0]*q_))),max(1,int(round(L[1]*q_)))]; st=[L[0]/m[0],L[1]/m[1]]
        a=lo[0]+st[0]*np.arange(m[0]+1);b=lo[1]+st[1]*np.arange(m[1]+1)
        y=np.stack(np.meshgrid(a,b,[lo[2],hi[2]],indexing='ij'),-1).reshape(-1,3)
        if o['anc']=='ker': z=np.linspace(lo[2],hi[2],max(1,int(round(L[2])))+1); y=np.stack(np.meshgrid(a,b,z,indexing='ij'),-1).reshape(-1,3); y=y[((y==lo)|(y==hi)).any(1)]
        g.py.append(y);g.pm.append((m,st,tot)); tot+=len(y)
    g.nphi=tot; g.nb=1+len(g.plates)
    # lattice index range
    C=np.array([[a,b,c_] for a in(0,n) for b in(0,n) for c_ in(0,n)],float)@g.Q.T+g.off
    g.lo=np.floor(C.min(0)).astype(int)-g.r-2; g.sh=np.ceil(C.max(0)).astype(int)+3-g.lo; g.na1=int(np.prod(g.sh))
    g.J={'c':1,'cG':2,'cb':1+g.nb,'cbs':1+2*g.nb}[o['shapes']]
    return g
def lin(a,b): return b*a
def add1(a,c): o=a.copy(); o[...,0]+=c; return o
def pw(a,p): v=a[...,0]; return jc(v**p,p*v**(p-1),p*(p-1)*v**(p-2),a)
def dist(g,xi):   # every formula is written so that nothing large cancels at a wall
    n=g.n; F=[]
    for i in range(3):
        for s,f in((1,xi[:,i]),(-1,n-xi[:,i])): F.append(j1(np.stack([f,s+0*f,0*f],-1),i))
    F=np.array(F); near=F[:,:,0].argmin(0); J=0; N=F[near,np.arange(len(xi))]
    for f in range(6):
        q=jm(N,pw(F[f],-1)); q=jm(q,q); q[near==f]=0; q[near==f,0]=1; J=J+q
    out=[jm(N,pw(J,-.5))]
    for lo,hi in g.plates:
        q=np.where(xi>hi,xi-hi,np.where(xi<lo,xi-lo,0.)); d=np.sqrt((q**2).sum(1)); o=np.zeros((len(xi),10)); o[:,0]=d; o[:,1:4]=q/d[:,None]; one=(q!=0).sum(1)==1
        for t,(i,j) in enumerate(PA): o[:,4+t]=np.where(one,0,((i==j)*(q[:,i]!=0)-q[:,i]*q[:,j]/d**2)/d)
        out.append(o)
    return out
def shares(g,xi):
    D=g.D; ds=np.array(dist(g,xi)); nb=len(ds); Nq=len(xi); near=ds[:,:,0].argmin(0); on=ds[:,:,0]<D
    ws=[];zs=[]
    for d in ds:
        t=d/D if D<1e5 else 0*d; u=add1(-t,1.); u2=jm(u,u); w=jm(u2,pw(d,-1)); w[d[:,0]>=D]=0; ws.append(w); zs.append(jm(d,pw(u2,-1)))
    ws=np.array(ws);zs=np.array(zs); s=np.zeros_like(ds); far=~on.any(0); ch=np.zeros((Nq,10)); ch[far,0]=1; mH=np.zeros_like(ds); gs=np.zeros_like(ds)
    for b in range(nb):
        m=(near==b)&~far
        if not m.any(): continue
        z=zs[b][m]; R=sum(ws[c][m] for c in range(nb) if c!=b)+0*z; R[:,0]+=1/D; q=jm(z,R); sn=pw(add1(q,1.),-1); e=jm(sn,q)
        s[b][m]=sn; h=lambda v:jc(3*v[:,0]**2-2*v[:,0]**3,6*v[:,0]*(1-v[:,0]),6-12*v[:,0],v); x=h(e); mH[b][m]=add1(x,-1.); se=jm(sn,e); gs[b][m]=16*jm(se,se)
        for c in range(nb):
            if c==b: continue
            sc=jm(jm(ws[c][m],z),sn); s[c][m]=sc; H=h(sc); mH[c][m]=-H; x=x-H; t=jm(sc,add1(-sc,1.)); gs[c][m]=16*jm(t,t)
        ch[m]=x
    out=[(ch,list(mH))]; Z=np.zeros_like(ch); gs=list(gs)
    if 'G' in g.o['shapes']: out.append((sum(gs),gs))
    if 'b' in g.o['shapes']: out+=[(gs[b],[gs[c] if c==b else Z for c in range(nb)]) for b in range(nb)]
    if 's' in g.o['shapes']:
        for b in range(nb): q=jm(gs[b],s[b]); out.append((q,[q if c==b else Z for c in range(nb)]))
    return out
def rho(g,b,xi):   # -> ids, jets (Nq,K,10)
    if g.o['anc']=='ker':
        Y=g.ry if b==0 else g.py[b-1]; base=0 if b==0 else g.pm[b-1][2]; d=dist(g,xi)[b]; Rm=np.sqrt(g.o['R']**2+g.o['c2']*g.D**2)
        k=np.where(((Y>xi.min(0)-Rm)&(Y<xi.max(0)+Rm)).all(1))[0]; Yk=Y[k]; dd=g.o['c2']*jm(d,d); dd[:,0]+=g.o['R']**2; iv=pw(dd,-1)
        r=xi[:,None]-Yk[None]; q=np.zeros((len(xi),len(k),10)); q[...,0]=(r**2).sum(-1); q[...,1:4]=2*r; q[...,4:7]=2
        t=jm(q,iv[:,None]); v=np.minimum(t[...,0],1); N=jc((1-v)**4,-4*(1-v)**3,12*(1-v)**2,t)
        S=N.sum(1); act=(d[:,0]<g.D)&(S[:,0]>0); I=np.zeros_like(S); I[act]=pw(S[act],-1); J=jm(N,I[:,None]); u=np.abs(J).max((0,2))>0; return base+k[u],J[:,u],Yk[u]
    if b==0:
        q_=g.o['asp']; xi=xi*q_; k0=np.floor(xi-1).astype(int); lo=k0.min(0);hi=k0.max(0)+3; lo=np.maximum(lo,-1);hi=np.minimum(hi,g.n*q_+1)
        f=[float(q_)**np.arange(3)*bs3(2,xi[:,i,None]-np.arange(lo[i],hi[i]+1)+1.5) for i in range(3)]
        J=jm(jm(j1(f[0],0)[:,:,None,None],j1(f[1],1)[:,None,:,None]),j1(f[2],2)[:,None,None,:])
        ids=g.rmap[lo[0]+1:hi[0]+2,lo[1]+1:hi[1]+2,lo[2]+1:hi[2]+2].ravel(); J=J.reshape(len(xi),-1,10); Y=g.ry
        base=0
    else:
        (lo,hi),(m,st,base)=g.plates[b-1],g.pm[b-1]; fs=[];ix=[]
        for i in range(2):
            z=(xi[:,i]-lo[i])/st[i]; k=np.arange(int(np.floor(z.min()))-1,int(np.ceil(z.max()))+2)
            f=bs3(2,z[:,None]-k+1.5); f[...,1]/=st[i];f[...,2]/=st[i]**2; fs.append(j1(f,i)); ix.append(np.clip(k,0,m[i]))
        T=hi[2]-lo[2]; t=np.clip((xi[:,2]-lo[2])/T,0,1); q=np.stack([t**3*(10-15*t+6*t*t),30*t*t*(1-t)**2/T,60*t*(1-t)*(1-2*t)/T**2],-1); c=-q;c=c.copy();c[...,0]+=1
        fs.append(j1(np.stack([c,q],1),2)); ix.append(np.array([0,1]))
        J=jm(jm(fs[0][:,:,None,None],fs[1][:,None,:,None]),fs[2][:,None,None,:]).reshape(len(xi),-1,10)
        I=np.meshgrid(*ix,indexing='ij'); ids=((I[0]*(m[1]+1)+I[1])*2+I[2]).ravel(); Y=g.py[b-1]
    u,inv=np.unique(ids,return_inverse=True); O=np.zeros((len(xi),len(u),10)); 
    for a in range(len(ids)): O[:,inv[a]]+=J[:,a]
    keep=np.abs(O).max((0,2))>0; u=u[keep]
    return base+u,O[:,keep],Y[u]
EPS=np.zeros((3,3,3)); 
for a,b,c in((0,1,2),(1,2,0),(2,0,1)): EPS[a,b,c]=1;EPS[a,c,b]=-1
def loads(X,g):
    n=g.n; xi=(X-g.off)@g.Q/n*np.pi; x,y,z=xi.T; f=[]
    f.append([np.sin(y)*np.cos(z),0*x,0*x]);f.append([np.sin(2*z),np.cos(x)*np.sin(z),np.sin(y)]);f.append([y*z,-x*z*np.cos(y),x*x*y])
    f.append([np.sin(3*y),np.sin(3*z),np.sin(2*x)])
    return np.array(f)@g.Q.T if False else np.einsum('ij,fjq->fiq',g.Q,np.array(f))
def prim(r,x,lo,hi): # P_i = sum_{j>=i} B_j over i in lo..hi ; value, first, second
    c=int(np.floor(x.max()))+1; top=max(hi,c); j=np.arange(lo,top+1); B=bs3(r,x[...,None]-j); P=np.cumsum(B[...,::-1,:],-2)[...,::-1,:]; return P[...,:hi-lo+1,:]
def cell(args):
    g,c,X,W=args; r=g.r; kind=g.o['set']; xi=(X-g.off)@g.Q; Nq=len(X)
    SH=[(jrot(c_,g.Q),[jrot(h,g.Q) for h in hs]) for c_,hs in shares(g,xi)]; J_=len(SH)
    act=[b for b in range(g.nb) if max(np.abs(hs[b][:,1:]).max() for _,hs in SH)>0]; R=[]
    lo=c-r;hi=c.copy()
    for b in act:
        ids,J,Y=rho(g,b,xi); Y=Y@g.Q.T+g.off; R.append((b,ids,jrot(J,g.Q),Y))
        if kind=='anch': fy=np.floor(Y).astype(int); lo=np.minimum(lo,fy.min(0)-r); hi=np.maximum(hi,fy.max(0))
    nw=hi-lo+1; I=[np.arange(lo[i],hi[i]+1) for i in range(3)]
    B=[j1(bs3(r,X[:,i,None]-I[i]),i) for i in range(3)]; M=[j1(bs3(r-1,X[:,i,None]-I[i]),i) for i in range(3)]
    nf=int(np.prod(nw)); V=np.zeros((Nq,3,3*nf*J_));T=np.zeros((Nq,3,3,3*nf*J_))   # v_i ; d_l v_i
    for k in range(3):
        f=[M[i] if i==k else B[i] for i in range(3)]; base=jm(jm(f[0][:,:,None,None],f[1][:,None,:,None]),f[2][:,None,None,:]).reshape(Nq,nf,10)
        for sj,(chi,_) in enumerate(SH):
            if not chi.any(): continue
            J=jm(chi[:,None],base); s=slice((3*sj+k)*nf,(3*sj+k+1)*nf)
            for i in range(3):
                for j in range(3):
                    e=EPS[i,j,k]
                    if e:
                        V[:,i,s]+=e*J[...,1+j]
                        for l in range(3): T[:,l,i,s]+=e*J[...,HI[l,j]]
    def addpsi(P,H,V,T): # P (Nq,m,10)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    e=EPS[i,j,k]
                    if e:
                        V[:,i]+=e*P[...,1+j]*H[:,1+k,None]
                        for l in range(3): T[:,l,i]+=e*(P[...,HI[l,j]]*H[:,1+k,None]+P[...,1+j]*H[:,HI[l,k],None])
    phc=[];Vp=[];Tp=[]
    for b,ids,J,Y in R:
        if kind=='anch':
            import path; gx,gw=np.polynomial.legendre.leggauss((3*r+1)//2); P=path.psi(r,X,Y,J,lo.astype(np.int64),nw.astype(np.int64),gx,gw)
        for sj,(_,hs) in enumerate(SH):
            H=hs[b]
            if not H.any(): continue
            if kind=='anch': q=slice(3*nf*sj,3*nf*(sj+1)); addpsi(P,H,V[:,:,q],T[:,:,:,q])
            m=len(ids);v=np.zeros((Nq,3,m));t=np.zeros((Nq,3,3,m)); addpsi(J,H,v,t); phc.append(ids+sj*g.nphi);Vp.append(v);Tp.append(t)
    a=np.ravel_multi_index(np.meshgrid(*[I[i]-g.lo[i] for i in range(3)],indexing='ij'),g.sh).ravel()
    ga=np.concatenate([a+k*g.na1 for k in range(3*J_)]); 
    if phc: ga=np.concatenate([ga]+[3*J_*g.na1+p for p in phc]); V=np.concatenate([V]+Vp,-1);T=np.concatenate([T]+Tp,-1)
    T=T.reshape(9*Nq,-1); nz=np.abs(T).max(0)>0; ga=ga[nz]; T=T[:,nz]*np.repeat(np.sqrt(W),9)[:,None]
    if g.o['mass']>0: T=np.concatenate([T,V.reshape(3*Nq,-1)[:,nz]*np.repeat(np.sqrt(W*g.o['mass']),3)[:,None]])
    F=np.einsum('fiq,qim,q->mf',loads(X,g),V[:,:,nz],W)
    return ga,T,F
def job(a):
    g,L=a; N=(3*g.na1+g.nphi)*g.J; K=sp.csr_matrix((N,N)); b=np.zeros((N,4)); r=[];c=[];v=[];cnt=0
    for x in L:
        ga,T,F=cell((g,)+x); np.add.at(b,ga,F); m=len(ga); A=T.T@T; r.append(np.repeat(ga,m));c.append(np.tile(ga,m));v.append(A.ravel()); cnt+=m*m
        if cnt>1.2e7: K=K+sp.csr_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(N,N)); r=[];c=[];v=[];cnt=0
    if cnt: K=K+sp.csr_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(N,N))
    return K,b
def quad(g):
    n=g.n; q=g.o['q']; x,w=np.polynomial.legendre.leggauss(q); ax=[]
    for i in range(3):
        br={0.,float(n)}; [br.update((lo[i],hi[i])) for lo,hi in g.plates]
        if np.allclose(g.Q,np.eye(3)): br.update([k-g.off[i] for k in range(0,n+2) if 0<k-g.off[i]<n])
        br=sorted(br); P=[];Wt=[]
        for a,b in zip(br[:-1],br[1:]):
            if b-a<1e-12: continue
            m=max(1,int(np.ceil((b-a)-1e-9))); h=(b-a)/m
            for j in range(m): P.append(a+h*(j+(x+1)/2));Wt.append(w*h/2)
        ax.append((np.concatenate(P),np.concatenate(Wt)))
    xi=np.stack(np.meshgrid(*[a[0] for a in ax],indexing='ij'),-1).reshape(-1,3); W=np.einsum('i,j,k->ijk',*[a[1] for a in ax]).ravel()
    for lo,hi in g.plates: ok=~((xi>lo)&(xi<hi)).all(1); xi=xi[ok];W=W[ok]
    X=xi@g.Q.T+g.off; c=np.floor(X).astype(int); u,inv=np.unique(c,axis=0,return_inverse=True); inv=inv.ravel(); od=np.argsort(inv,kind='stable'); sp_=np.split(od,np.cumsum(np.bincount(inv))[:-1])
    return [(u[i],X[s],W[s]) for i,s in enumerate(sp_)],len(X)
def assemble(g,np_):
    L,nq=quad(g); m=48; ch=[(g,L[i:i+m]) for i in range(0,len(L),m)]
    st=[]; b=0   # stack of (size, matrix): merge equals
    def push(K):
        k=1; st.append((k,K))
        while len(st)>1 and st[-1][0]==st[-2][0]: (k,A),(_,B)=st.pop(),st.pop(); st.append((2*k,A+B))
    if np_==1:
        for c in ch: K,f=job(c); push(K); b=b+f
    else:
        with Pool(np_) as p:
            for i in range(0,len(ch),2*np_):
                for K,f in p.imap_unordered(job,ch[i:i+2*np_]): push(K); b=b+f; del K
    K=st.pop()[1]
    while st: K=K+st.pop()[1]
    return K.tocsr(),b,nq
def ghost(g):   # integral over the whole lattice box of |grad curl a|^2, exact; zero for every lattice gradient
    r=g.r; x,w=np.polynomial.legendre.leggauss(r+1); x=(x+1)/2;w=w/2; Gm=[]
    for i in range(3):
        n=g.sh[i]; X=(np.arange(0,n+r+1)[:,None]+x).ravel(); W=np.tile(w,n+r+1); f=[[sp.csr_matrix(np.where(np.abs(v)>0,v,0)*np.sqrt(W)[:,None]) for v in np.moveaxis(bs3(p,X[:,None]-np.arange(n)),-1,0)] for p in(r,r-1)]; Gm.append(f)
    R=[[0]*3 for _ in range(3)]
    for l in range(3):
        for i in range(3):
            t=[]
            for j in range(3):
                for k in range(3):
                    if EPS[i,j,k]: o=[0,0,0]; o[j]+=1;o[l]+=1; t.append((k,EPS[i,j,k],o))
            for k,e,o in t:
                for k2,e2,o2 in t:
                    M=[Gm[a][int(a==k)][o[a]].T@Gm[a][int(a==k2)][o2[a]] for a in range(3)]; R[k][k2]=R[k][k2]+e*e2*sp.kron(sp.kron(M[0],M[1]),M[2]).tocsr()
    return sp.bmat(R).tocsr()
# ---- solver
def prol(g,sh,lo,k):   # coarse -> fine for component k on box (lo,sh); returns P, new lo, sh
    lc=np.floor_divide(lo-g.r-1,2); hc=np.floor_divide(lo+sh-1,2); sc=hc-lc+1; Ps=[]
    for i in range(3):
        p=g.r-1 if i==k else g.r; r=[];c=[];v=[]
        for I in range(sc[i]):
            for q in range(p+2):
                f=2*(I+lc[i])+q-lo[i]
                if 0<=f<sh[i]: r.append(f);c.append(I);v.append(2.**-p*comb(p+1,q))
        Ps.append(sp.csr_matrix((v,(r,c)),shape=(sh[i],sc[i])))
    return sp.kron(sp.kron(Ps[0],Ps[1]),Ps[2]).tocsr(),lc,sc
def patches(sh,w,ok,J=1):  # list of index arrays (np,size), -1 = absent; w vertices wide, all edges of those vertices
    na=int(np.prod(sh)); pos=np.stack(np.meshgrid(*[np.arange(-w+1,s) for s in sh],indexing='ij'),-1).reshape(-1,3); out=[]
    for k in range(3):
        o=np.stack(np.meshgrid(*[np.arange(w+(i==k)) for i in range(3)],indexing='ij'),-1).reshape(-1,3)
        q=pos[:,None]+o[None]; good=((q>=0)&(q<sh)).all(-1); id_=np.where(good,((q[...,0]*sh[1]+q[...,1])*sh[2]+q[...,2])+k*na,-1); out.append(id_)
    P=np.concatenate(out,1); P=np.concatenate([np.where(P>=0,P+3*na*j,-1) for j in range(J)],1); P=np.where((P>=0)&ok[np.maximum(P,0)],P,-1); P=P[(P>=0).any(1)]; return P
def gradvec(sh,w,J):   # columns: gradients of the w^3 scalars of a patch, in the order of patches()
    V=np.stack(np.meshgrid(*[np.arange(w)]*3,indexing='ij'),-1).reshape(-1,3); R=[]
    for k in range(3):
        o=np.stack(np.meshgrid(*[np.arange(w+(i==k)) for i in range(3)],indexing='ij'),-1).reshape(-1,3); e=np.eye(3,dtype=int)[k]
        R.append((o[:,None]==V[None]).all(-1)*1.-(o[:,None]==V[None]+e).all(-1)*1.)
    return np.kron(np.eye(J),np.concatenate(R))
def reginv(A,g,cut):   # A scaled, g scaled kernel vectors: inverse off the kernel, zero on it
    g=g/np.maximum(np.sqrt((g**2).sum(-2,keepdims=True)),1e-300); g=g*(np.abs(A@g).max(-2,keepdims=True)<1e-9);   # only true null vectors
    q,s,_=np.linalg.svd(g,full_matrices=False); q=q*(s>1e-8*s[...,:1])[...,None,:]
    N=q@np.swapaxes(q,-1,-2); I=np.eye(A.shape[-1]); A=(I-N)@A@(I-N)+N; e,U=np.linalg.eigh((A+np.swapaxes(A,-1,-2))/2); inv=np.where(e>cut,1/np.where(e>0,e,1),0)
    return (U*inv[...,None,:])@np.swapaxes(U,-1,-2)-N,e
def schwarz(K,Y,P,cut,g0=None):
    n=K.shape[0]; s=P.shape[1]; K=K.tocsr(); K.sort_indices(); R=[];C=[];V=[]; bt=max(1,int(min(4e6//(s*s),1e8//(s*(Y.L.shape[1] if Y is not None else 1))))); low=[]
    for a in range(0,len(P),bt):
        p=P[a:a+bt]; q=np.maximum(p,0); I=np.repeat(q[:,:,None],s,2);J=np.repeat(q[:,None,:],s,1); m=(p>=0); mm=m[:,:,None]&m[:,None,:]
        A=np.asarray(K[I.ravel(),J.ravel()]).reshape(I.shape)*mm; dg0=np.einsum('pii->pi',A).copy()
        if Y is not None: y=Y.get(q)*m[:,:,None]; A=A-y@y.transpose(0,2,1)
        d=np.where(dg0>0,dg0,1)**-.5; A=A*d[:,:,None]*d[:,None,:]+(~m)[:,:,None]*np.eye(s)
        if g0 is not None: B,_=reginv(A,g0[None]*m[:,:,None]/d[:,:,None],cut)
        else: e,U=np.linalg.eigh(A); B=(U*np.where(e>cut,1/np.where(e>0,e,1),0)[:,None,:])@U.transpose(0,2,1)
        Z=B*d[:,:,None]*d[:,None,:]*mm
        z=Z.ravel()!=0; R.append(I.ravel()[z]);C.append(J.ravel()[z]);V.append(Z.ravel()[z])
        if sum(map(len,R))>2e7: M=sp.csr_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(n,n)); M=M.tocoo(); R=[M.row];C=[M.col];V=[M.data]
    return sp.csr_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(n,n))
class LR:  # coupling to the wall numbers with these taken out: C (sparse) x L (dense, shared)
    def __init__(s,C,L): s.C=C.tocsr();s.L=L;s.Ct=s.C.T.tocsr()
    def dot(s,v): return s.C@(s.L@v)
    def tdot(s,x): return s.L.T@(s.Ct@x)
    def get(s,q): t=s.C[q.ravel()]; r=np.where(np.diff(t.indptr)>0)[0]; o=np.zeros((q.size,s.L.shape[1])); o[r]=t[r]@s.L; return o.reshape(q.shape+(-1,))
    def coarse(s,P): return LR(P.T.tocsr()@s.C,s.L)
STOP=['']
def cg(A,M,b,tol,mx,hist=None):
    x=0*b;r=b.copy();z=M(r);p=z;rz=r@z;E=[0.];al=[];be=[];r0=rz
    for i in range(mx):
        q=A(p);a=rz/(p@q);x=x+a*p;r=r-a*q;E.append(E[-1]+a*rz);z=M(r);rn=r@z;al.append(a)
        STOP[0]='tol' if 0<rn<tol*r0 else 'NOT POSITIVE' if (rn<=0 or a<0 or not np.isfinite(rn)) else 'max'
        if rn<tol*r0 or rn<=0 or not np.isfinite(rn): break
        if a<0: E.pop();al.pop();break
        if hist is not None: hist.append(rn/r0)
        be.append(rn/rz);p=z+be[-1]*p;rz=rn
    m=len(al);T=np.zeros((m,m))
    for i in range(m):
        T[i,i]=1/al[i]+(be[i-1]/al[i-1] if i else 0)
        if i: T[i,i-1]=T[i-1,i]=np.sqrt(be[i-1])/al[i-1]
    ev=np.linalg.eigvalsh(T); E=np.array(E); er=1-E/E[-1]; f=lambda t:int(np.argmax(er<t)); return x,(f(1e-2),f(1e-4),f(1e-8)),m,ev,E[-1]
def run(o):
    t0=time.time(); g=setup(o); t9=time.time();K,b,nq=o.pop('pre') if o.get('last') else o['pre']; t1=time.time(); na=3*g.na1*g.J
    if o['gh']>0:
        R=ghost(g); R=sp.kron(sp.identity(g.J),R) if g.J>1 else R; K=(K+o['gh']*sp.block_diag([R,sp.csr_matrix((K.shape[0]-na,)*2)])).tocsr()
    dg=K.diagonal(); mx=dg.max(); ok=dg>1e-20*mx; b[~ok]=0
    # exact kernel check: random lattice scalar q -> (grad q, q(y))
    rec={k:v for k,v in o.items() if k not in('pre','hist','last')}
    if o['set'] in('anch','closed'):
        rng=np.random.default_rng(1); S=g.sh; u=[];up=[]; Y=np.concatenate([g.ry]+g.py)@g.Q.T+g.off; f=[bs(g.r,Y[:,i,None]-np.arange(S[i])-g.lo[i]) for i in range(3)]
        for j in range(g.J):
            q=np.zeros(S); q[1:-2,1:-2,1:-2]=rng.standard_normal(tuple(S-3))
            for k in range(3): u.append((q-np.roll(q,1,k)).ravel())   # d B_i = M_i - M_{i+1}
            up.append(np.einsum('ka,kb,kc,abc->k',*f,q))
        u+=up
        u=np.concatenate(u); w=rng.standard_normal(len(u)); rec['kernel']=float((u@(K@u))/(u**2@K.diagonal())); rec['kernel_ctl']=float((w@(K@w))/(w**2@K.diagonal()))
    Kaa=K[:na,:na].tocsr(); Kpp=K[na:,na:]; Cc=K[:na,na:].tocsr(); del K; b1=b[:na].copy()
    if o['set']=='closed': raise SystemExit('closed: only the kernel check')
    kp=np.where(Kpp.diagonal()>1e-20*mx)[0]; Kp=Kpp[kp][:,kp].toarray(); d=np.diag(Kp)**-.5; e,U=np.linalg.eigh(Kp*d[:,None]*d); z=e>o['pcut']; L=(d[:,None]*U[:,z])*e[z]**-.5
    Y=LR(Cc[:,kp],L); bp=L.T@b[na:][kp]; b1=b1-Y.dot(bp); rec['Ephi']=(bp**2).sum(0).tolist(); rec.update(nphi=len(kp),phinull=int((~z).sum()),phimin=float(e[z][0]))
    S=lambda x:Kaa@x-Y.dot(Y.tdot(x))
    # levels
    lev=[(Kaa,Y,np.array(g.sh),np.array(g.lo),None,ok[:na])]; cyc=[]
    while len(lev[-1][5])and lev[-1][5].sum()>o['nc'] and len(lev)<6:
        k,y,sh,lo,_,_=lev[-1]; r=[prol(g,sh,lo,i) for i in range(3)]; P=sp.block_diag([x[0] for x in r]*g.J).tocsr(); kc=(P.T@k@P).tocsr(); dd=kc.diagonal(); lev.append((kc,y.coarse(P),r[0][2],r[0][1],P,dd>1e-20*dd.max()))
    Zs=[schwarz(l[0],l[1],patches(l[2],o['w'],l[5],g.J),o['cut'],gradvec(l[2],o['w'],g.J) if o['set']=='anch' else None) for l in lev[:-1]]
    l=lev[-1]; id_=np.where(l[5])[0]; A=l[0][id_][:,id_].toarray()-(lambda t:t@t.T)(l[1].get(id_)); d=l[0].diagonal()[id_]**-.5; A=A*d[:,None]*d
    if o['set']=='anch':
        sh=l[2]; n1=int(np.prod(sh)); G_=[]
        for k in range(3): E1=[sp.identity(sh[i])-(sp.diags([np.ones(sh[i]-1)],[-1]) if i==k else 0*sp.identity(sh[i])) for i in range(3)]; G_.append(sp.kron(sp.kron(E1[0],E1[1]),E1[2]))
        G_=sp.kron(sp.identity(g.J),sp.vstack(G_)).tocsr()[id_].toarray(); G_=G_[:,np.abs(G_).max(0)>0]; edge=None
        # a scalar whose slope leaves the box has no effect outside: all kept
        B,e=reginv(A,G_/d[:,None],o['cut'])
    else: e,U=np.linalg.eigh(A); B=(U*np.where(e>o['cut'],1/np.where(e>0,e,1),0))@U.T
    Lc=B*d[:,None]*d; rec['coarse']=[int(len(id_)),int((e<=o['cut']).sum()),float(e[e>o['cut']][0])]
    def low(r,i):  # added levels from i on
        if i==len(Zs): x=0*r; x[id_]=Lc@r[id_]; return x
        x=Zs[i]@r; P=lev[i+1][4]; return x+P@low(P.T@r,i+1)
    add=lambda r:low(r,0)
    P1=lev[1][4] if len(lev)>1 else None
    # finest patches damped so that the cycle stays positive
    def top(M):
        x=np.random.default_rng(2).standard_normal(na)*ok[:na]; x=M(S(x))
        for _ in range(12): x=M(S(x)); nr=np.linalg.norm(x); x/=nr
        return nr
    t2=time.time(); rec.update(na=int(ok[:na].sum()),nq=nq,nnz=int(Kaa.nnz),nnzpre=int(sum(z.nnz for z in Zs)),nnzC=int(Cc.nnz),levels=len(lev),t_asm=round(t1-t0,1),t_set=round(t2-t1,1))
    if len(lev)>1:   # V-cycle: one damped patch sweep before and after on every level
        Sl=[(lambda x,l=l:l[0]@x-l[1].dot(l[1].tdot(x))) for l in lev]; om=[]
        for i in range(len(Zs)):
            x=np.random.default_rng(2).standard_normal(Zs[i].shape[0])*lev[i][5]
            for _ in range(15): x=Zs[i]@Sl[i](x); nr=np.linalg.norm(x); x/=nr
            if o['top']=='lan':   # largest value by a Lanczos run from two random starts; the power estimate is kept for comparison
                rg=np.random.default_rng(5); t=0.
                for _ in range(2): t=max(t,cg(Sl[i],lambda x:Zs[i]@x,Sl[i](rg.standard_normal(Zs[i].shape[0])*lev[i][5]),0.,40)[3][-1])
                rec.setdefault('tops',[]).append([float(nr),float(t)]); nr=max(nr,1.02*t)
            om.append(1.7/nr)
        def vc(r,i):
            if i==len(Zs): x=0*r; x[id_]=Lc@r[id_]; return x
            P=lev[i+1][4]; x=om[i]*(Zs[i]@r); s=r-Sl[i](x); x=x+P@vc(P.T@s,i+1); s=r-Sl[i](x); return x+om[i]*(Zs[i]@s)
        cycle=lambda r:vc(r,0); rec['om']=[float(1.7/t) for t in om]
    for nm,M in (('add',add),)+((('cyc',cycle),) if len(lev)>1 else ()):
        out=[]; why=[]
        for f in range(4): x,st,m,ev,E=cg(S,M,b1[:,f],o['tol'],o['mx'],hist=o.get('hist')); out.append((st,m,[float(t) for t in ev[:3]],float(ev[-1]),float(E))); why.append(STOP[0])
        rec[nm+'_stop']=why; rec[nm]=out; rec[nm+'_steps']=[max(q[0][j] for q in out) for j in range(3)]; rec[nm+'_min']=min(q[2][0] for q in out); rec[nm+'_E']=[q[4] for q in out]; rec[nm+'_max']=max(q[3] for q in out)
    rec['t_sol']=round(time.time()-t2,1)
    import resource; rec['gb']=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2)
    return rec
DEF=dict(set='anch',path='line',n=4,r=2,D=2.,rot='0',off=.137,plate=0,gap=.1,q=4,w=2,shapes='c',ws='2,3',np=4,mass=0.,asp=1,anc='near',R=1.5,c2=4.,cut=1e-13,gh=0.,pcut=1e-11,nc=1200,mx=600,tol=1e-14,top='pow',tag='')
if __name__=='__main__':
    o=dict(DEF)
    for a in sys.argv[1:]:
        k,v=a.split('=');o[k]=type(DEF[k])(v)
    import os; o['pre']=assemble(setup(o),o['np'])
    WS=list(map(int,o['ws'].split(',')))
    for w in WS:
        o['w']=w; o['last']=w==WS[-1]; r=run(o); print({k:v for k,v in r.items() if k not in('add','cyc')},flush=True)
        import os; os.makedirs('out',exist_ok=True); open('out/res.jsonl','a').write(json.dumps(r)+'\n')
