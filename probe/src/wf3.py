"""Weighted spline potential: u = lift + curl(W^2 N_j e_c) + grad N_j x grad share_i + numbers. Least viscous energy, sparse solve.
usage: wf.py scene G h np dmin options...   options: k (inverse gap K = sum of P_a P_b / P over pairs of wall pieces that are not joined; W^2 K and W^2 K^3 added), k2 (W^2 K^2 too), ang (number's field spread round the hole, not at one cut), num (number for the handle), film (share functions), false (a number on a body with no handle)"""
import sys, time, numpy as np, scipy.sparse as sp, pypardiso
from geo import *
name, G, h, npt, dmin = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]); opt=sys.argv[6:]; t0=time.time()
s = scene(name, G); L=s['L']; nb=len(s['bodies'])
IX = {(0,0):4,(1,1):5,(2,2):6,(0,1):7,(1,0):7,(0,2):8,(2,0):8,(1,2):9,(2,1):9}; PQ=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
def mul(a,b):
    r=np.empty(np.broadcast(a,b).shape); r[0]=a[0]*b[0]
    for i in range(3): r[1+i]=a[1+i]*b[0]+a[0]*b[1+i]
    for k,(i,j) in enumerate(PQ): r[4+k]=a[4+k]*b[0]+a[0]*b[4+k]+a[1+i]*b[1+j]+a[1+j]*b[1+i]
    return r
def fun(a,f,f1,f2):
    r=np.empty_like(a); r[0]=f
    for i in range(3): r[1+i]=f1*a[1+i]
    for k,(i,j) in enumerate(PQ): r[4+k]=f1*a[4+k]+f2*a[1+i]*a[1+j]
    return r
rec = lambda a: fun(a,1/a[0],-1/a[0]**2,2/a[0]**3)
def lin(X,a,c,sg):
    r=np.zeros((10,len(X))); r[0]=sg*(X[:,a]-c); r[1+a]=sg; return r
def dbox(X,q):
    """distance to a box from outside, with two derivatives"""
    v=np.where(X<q[:,0],X-q[:,0],np.where(X>q[:,1],X-q[:,1],0.)); on=(v!=0); d=np.sqrt((v*v).sum(1)); r=np.zeros((10,len(X))); r[0]=d
    for i in range(3): r[1+i]=v[:,i]/d
    for k,(i,j) in enumerate(PQ): r[4+k]=((i==j)*on[:,i]-v[:,i]*v[:,j]/d**2)/d
    return r
def step(x,a,b):
    """smooth step 0 to 1 from a to b with three derivatives"""
    w=b-a; t=np.clip((x-a)/w,0,1); return t**3*(10-15*t+6*t*t), 30*t*t*(1-t)**2/w, 60*t*(1-t)*(1-2*t)/w**2, 60*(1-6*t+6*t*t)*((t>0)&(t<1))/w**3
bl = lambda a: fun(a, a[0]**2*(3-2*a[0]), 6*a[0]*(1-a[0]), 6-12*a[0])
def joined(i,j,k):
    if i<0: return j//2!=k//2          # neighbouring vessel walls meet at an edge
    a,b=s['bodies'][i][j],s['bodies'][i][k]; return bool(np.all((a[:,0]<=b[:,1]+1e-12)&(b[:,0]<=a[:,1]+1e-12)))
def shares(X):
    """W and blended shares theta_i (vessel first)"""
    ph=[np.zeros((10,len(X))) for _ in range(nb+1)]; pc=[]; global KG
    for k in range(6):
        if s['walls'][k]: a=k//2; p=rec(lin(X,a,L[a] if k%2 else 0.,-1. if k%2 else 1.)); ph[0]+=p; pc.append((-1,k,p))
    for i,b in enumerate(s['bodies']):
        for j,q in enumerate(b): p=rec(dbox(X,q)); ph[1+i]+=p; pc.append((i,j,p))
    W=rec(sum(ph))
    if 'k' in opt:
        KG=np.zeros((10,len(X)))
        for m,(i,j,p) in enumerate(pc):
            o=[r for (i2,j2,r) in pc[:m] if not (i==i2 and joined(i,j,j2))]
            if o: KG+=mul(p,sum(o))
        KG=mul(KG,W)
    th=[bl(mul(p,W)) for p in ph]; T=rec(sum(th)); return W,[mul(t,T) for t in th]
# ---- vector fields as (3 values, 9 slopes [component][direction])
def curlJ(J,c):
    """grad J x e_c"""
    u=np.zeros((3,)+J.shape[1:]); g=np.zeros((3,3)+J.shape[1:]); a,b=(c+1)%3,(c+2)%3   # (grad J x e_c)_a = J_b , _b = -J_a
    u[a]=J[1+b]; u[b]=-J[1+a]
    for k in range(3): g[a,k]=J[IX[b,k]]; g[b,k]=-J[IX[a,k]]
    return u,g
eps=[(0,1,2),(1,2,0),(2,0,1)]
def crossG(J,T):
    """grad J x grad T"""
    u=np.empty((3,)+np.broadcast(J[0],T[0]).shape); g=np.empty((3,)+u.shape)
    for a,b,c in eps:
        u[a]=J[1+b]*T[1+c]-J[1+c]*T[1+b]
        for k in range(3): g[a,k]=J[IX[b,k]]*T[1+c]+J[1+b]*T[IX[c,k]]-J[IX[c,k]]*T[1+b]-J[1+c]*T[IX[b,k]]
    return u,g
axis=dict(floor=(2.1,2.1,.9),ring=(2.1,2.1,.9),cring=(2.1,2.1,.9),ulid=(2.1,2.1,.9),pipe=(2.,2.,2.))
def handle(X,T,cut):
    if 'ang' not in opt: return handle_cut(X,T,cut)
    # H = (angle round the axis of the hole)' / 2 pi, faded to nothing at the axis: spread evenly round the ring
    xc,yc,Rr=axis[name]; x=lin(X,0,xc,1.); y=lin(X,1,yc,1.); r2=mul(x,x)+mul(y,y); t=r2[0]/Rr**2; i=t<1; q=1/(2*np.pi*Rr**2); ti=np.where(i,1.,t)
    g=q*np.where(i,10*t**2-15*t**3+6*t**4,1/ti); g1=q/Rr**2*np.where(i,20*t-45*t**2+24*t**3,-1/ti**2); g2=q/Rr**4*np.where(i,20-90*t+72*t**2,2/ti**3)
    g=mul(fun(r2,g,g1,g2),T); a=curlJ(-mul(g,y),0); b=curlJ(mul(g,x),1); return a[0]+b[0],a[1]+b[1]
def handle_cut(X,T,cut):
    """curl(T H), H = S'(x) c(y) e_x: a step across a cut through the body, faded out inside the hole; J = S' c is a scalar"""
    (xa,xb),(ya,yb)=cut; _,S1,S2,S3=step(X[:,0],xa,xb); c0,c1,c2,_=step(X[:,1],yb,ya)   # one at ya, nothing at yb
    J=np.zeros((10,len(X))); J[0]=S1*c0; J[1]=S2*c0; J[2]=S1*c1; J[4]=S3*c0; J[5]=S1*c2; J[7]=S2*c1
    return curlJ(mul(T,J),0)
cuts=dict(floor=((1.3,2.9),(1.2,3.0)),duct=((.6,3.4),(0.,4.)),ring=((1.3,2.9),(1.2,3.0)),cring=((1.3,2.9),(1.2,3.0)),ulid=((1.3,2.9),(1.2,3.0)),pipe=((.6,3.4),(0.,4.)),two=((1.5,2.4),(3.2,5.0)),jet=None)
# a false handle on a plain box ('two'): the step crosses the first body on its side y < 3.2 and is faded beside it, as if a hole were there
off=np.array([.37,.21,.43])*h; nn=[int(np.ceil((L[a]+off[a])/h))+2 for a in range(3)]; Nn=int(np.prod(nn))
def spl(x,a):
    t=(x+off[a])/h; e=np.floor(t.mean()); t=t-e
    v=np.array([(1-t)**2/2, .5+t-t*t, t*t/2]); d=np.array([t-1,1-2*t,t])/h; dd=np.array([1.,-2.,1.])[:,None]*np.ones_like(t)/h**2
    return int(e),v,d,dd
ctr=[np.array([[min(q[a,0] for q in b),max(q[a,1] for q in b)] for a in range(3)]).mean(1) for b in s['bodies']]
br=breaks(s); cz=cuts[name]
if cz and ('num' in opt or 'false' in opt): br[0]=np.unique(np.concatenate([br[0],cz[0]])); br[1]=np.unique(np.concatenate([br[1],[cz[1][1]]]))
gr=[]
for a in range(3):
    c=grade(br[a], h/2, min(dmin,G/2) if G else dmin, 1/3.); l=np.arange(1,nn[a])*h-off[a]; c=np.concatenate([c,l[(l>0)&(l<L[a])]]); c=np.sort(c); c=c[np.concatenate([[True],np.diff(c)>1e-10])]; gr.append(c)
gx,gw=np.polynomial.legendre.leggauss(npt); gx=(gx+1)/2; gw=gw/2
film=list(range(1,nb+1)) if 'film' in opt else []; n3=3*(1+('w3' in opt)+('odd' in opt)+2*('k' in opt)+('k2' in opt)); nf=n3+len(film); nx=int('num' in opt or 'false' in opt); N=Nn*nf+nx
Kb=np.zeros((Nn,5,5,5,nf,nf)); kn=np.zeros(N); rh=np.zeros(N); c0=0.; pts=0
def groups(a):
    """intervals of one lattice cell, at most 6 at a time"""
    c=gr[a]; m=(c[1:]+c[:-1])/2; e=np.floor((m+off[a])/h).astype(int); out=[]
    for k in np.unique(e):
        i=np.where(e==k)[0]; out+=[i[j:j+5] for j in range(0,len(i),5)]
    return out
def fam(FJ):
    k=KG[:,None,:]; a=mul(k,FJ); b=mul(k,a); return [a,b,mul(k,b)] if 'k2' in opt else [a,mul(k,b)]
gg=[groups(a) for a in range(3)]; l3=np.stack(np.meshgrid(*[range(3)]*3,indexing='ij'),-1).reshape(-1,3); Of=l3[None]-l3[:,None]+2
def pt1(a,i): c=gr[a]; w=c[i+1]-c[i]; return (c[i][:,None]+w[:,None]*gx).ravel(), (w[:,None]*gw).ravel()
for ix in gg[0]:
  X0,w0=pt1(0,ix); ex,*Bx=spl(X0,0)
  for iy in gg[1]:
    X1,w1=pt1(1,iy); ey,*By=spl(X1,1)
    for iz in gg[2]:
      X2,w2=pt1(2,iz); ez,*Bz=spl(X2,2)
      X=np.stack(np.meshgrid(X0,X1,X2,indexing='ij'),-1).reshape(-1,3); keep=~insolid(s,X[:,0],X[:,1],X[:,2])
      if not keep.any(): continue
      X=X[keep]; w=np.sqrt(np.einsum('i,j,k->ijk',w0,w1,w2).ravel()[keep]); pts+=len(X)
      T3=lambda p,q,r: np.einsum('ai,bj,ck->abcijk',Bx[p],By[q],Bz[r]).reshape(27,-1)[:,keep]
      Nj=np.stack([T3(0,0,0),T3(1,0,0),T3(0,1,0),T3(0,0,1),T3(2,0,0),T3(0,2,0),T3(0,0,2),T3(1,1,0),T3(1,0,1),T3(0,1,1)])
      W,th=shares(X); FJ=mul(mul(W,W)[:,None,:],Nj); cols=[]
      for c in range(3): cols.append(curlJ(FJ,c)[1])
      tb=sum(th[1:])
      if 'w3' in opt:
          F3=mul(W[:,None,:],FJ)
          for c in range(3): cols.append(curlJ(F3,c)[1])
      if 'k' in opt:
          for F3 in fam(FJ):
              for c in range(3): cols.append(curlJ(F3,c)[1])
      if 'odd' in opt:
          F3=mul(tb[:,None,:],FJ)
          for c in range(3): cols.append(curlJ(F3,c)[1])
      for i in film: cols.append(crossG(Nj,th[i][:,None,:])[1])
      node=np.ravel_multi_index(np.meshgrid(ex+np.arange(3),ey+np.arange(3),ez+np.arange(3),indexing='ij'),nn).ravel()
      idx=np.concatenate([node*nf+k for k in range(nf)])
      if nx:
          o=1 if name not in('pipe','duct') else 0
          t=th[o] if name!='ulid' else th[1]+th[2]
          cols.append(handle(X,t,cz)[1][:,:,None,:]); idx=np.append(idx,N-1)
      Bm=np.concatenate(cols,2)*w; Bm=Bm.transpose(0,1,3,2).reshape(-1,len(idx))
      Q=Bm.T@Bm; m=27*nf   # columns: kind first, node second
      Kb[node[:,None],Of[...,0],Of[...,1],Of[...,2]]+=Q[:m,:m].reshape(nf,27,nf,27).transpose(1,3,0,2)
      if nx: kn[idx]+=Q[-1]
      # fixed part: lift of rigid motions, jet
      g0=np.zeros((3,3,len(X)))
      for i,v in enumerate(s['vel']):
          if v.any():   # a = v x r / 2 ; u = grad th x a + th v
              t=th[1+i]
              for c in range(3):
                  a1,a2=(c+1)%3,(c+2)%3; J=np.zeros((10,len(X))); J[0]=(v[a1]*(X[:,a2]-ctr[i][a2])-v[a2]*(X[:,a1]-ctr[i][a1]))/2; J[1+a2]=v[a1]/2; J[1+a1]=-v[a2]/2
                  g0+=curlJ(mul(t,J),c)[1]
      if s['jet']:
          m=(X[:,0]>s['jet'][0])&(X[:,0]<s['jet'][1]); _,py,pz=jetprof(s,X[:,1],X[:,2]); g0[0,1]+=m*py; g0[0,2]+=m*pz
      g0=(g0*w).reshape(-1); c0+=g0@g0; rh[idx]-=Bm.T@g0
if s['port']:   # work of a unit pressure at z=0: flux through that face = line integral of the potential round it, here by quadrature of u_z
    z0=np.zeros(1); ez,*Bz=spl(z0+1e-14,2)
    for ix in gg[0]:
      X0,w0=pt1(0,ix); ex,*Bx=spl(X0,0)
      for iy in gg[1]:
        X1,w1=pt1(1,iy); ey,*By=spl(X1,1); X=np.stack(np.meshgrid(X0,X1,z0,indexing='ij'),-1).reshape(-1,3); w=np.outer(w0,w1).ravel()
        T3=lambda p,q,r: np.einsum('ai,bj,ck->abcijk',Bx[p],By[q],Bz[r]).reshape(27,-1)
        Nj=np.stack([T3(0,0,0),T3(1,0,0),T3(0,1,0),T3(0,0,1),T3(2,0,0),T3(0,2,0),T3(0,0,2),T3(1,1,0),T3(1,0,1),T3(0,1,1)])
        W,th=shares(X); FJ=mul(mul(W,W)[:,None,:],Nj); node=np.ravel_multi_index(np.meshgrid(ex+np.arange(3),ey+np.arange(3),ez+np.arange(3),indexing='ij'),nn).ravel()
        for c in range(3): rh[node*nf+c]+=curlJ(FJ,c)[0][2]@w
        if 'w3' in opt:
            F3=mul(W[:,None,:],FJ)
            for c in range(3): rh[node*nf+3+c]+=curlJ(F3,c)[0][2]@w
        if 'k' in opt:
            for q,F3 in enumerate(fam(FJ)):
                for c in range(3): rh[node*nf+3*(1+('w3' in opt)+q)+c]+=curlJ(F3,c)[0][2]@w
        if 'odd' in opt:
            F3=mul(sum(th[1:])[:,None,:],FJ)
            for c in range(3): rh[node*nf+n3-3+c]+=curlJ(F3,c)[0][2]@w
        for k,i in enumerate(film): rh[node*nf+n3+k]+=crossG(Nj,th[i][:,None,:])[0][2]@w
        if nx: rh[N-1]+=handle(X,th[0],cz)[0][2]@w
ta=time.time()-t0
nd=np.argwhere(abs(Kb).max((1,2,3,4,5))>0)[:,0]; rows=[];cols=[];val=[]; ijk=np.array(np.unravel_index(np.arange(Nn),nn)).T
for a in range(5):
    for b_ in range(5):
        for c in range(5):
            q=Kb[:,a,b_,c]; on=np.where(abs(q).max((1,2))>0)[0]
            if not len(on): continue
            t=np.ravel_multi_index((ijk[on]+np.array([a,b_,c])-2).T,nn)
            i=on[:,None,None]*nf+np.arange(nf)[None,:,None]; j=t[:,None,None]*nf+np.arange(nf)[None,None,:]; i,j=np.broadcast_arrays(i,j); v=q[on]; m=(j>=i)
            rows.append(i[m]);cols.append(j[m]);val.append(v[m])
M=Nn*nf; K=sp.csr_matrix((np.concatenate(val),(np.concatenate(rows),np.concatenate(cols))),shape=(M,M)); del Kb,rows,cols,val
dg=K.diagonal(); use=dg>1e-14*np.median(dg[dg>0]); K=K[use][:,use]; sc=1/np.sqrt(dg[use]); K=(sp.diags(sc)@K@sp.diags(sc)).tocsr(); K.sort_indices(); full=K+sp.triu(K,1).T
b=rh[:M][use]*sc; res=[]
if nx: sn=1/np.sqrt(kn[-1]); k1=kn[:M][use]*sc*sn; bn=rh[-1]*sn
for rg in (1e-8,1e-10):
    A=(K+rg*sp.identity(K.shape[0],format='csr')).tocsr(); A.sort_indices(); f=pypardiso.PyPardisoSolver(mtype=2); f.factorize(A)
    def sol(r):
        x=f.solve(A,r.copy())
        for _ in range(4): x=x+f.solve(A,r-full@x)
        return x
    x=sol(b); y=0.
    if nx: z=sol(k1); y=(bn-k1@x)/(1-k1@z); x=x-y*z
    e=x@(full@x)-2*b@x+c0
    if nx: e+=2*y*(k1@x)+y*y-2*bn*y
    res.append((e, b@x+(bn*y if nx else 0))); f.free_memory(everything=True)
num=f' number {y*sn:+.5f}' if nx else ''
print(f'RESULT wf {name} G {G} h {h} np {npt} dmin {dmin} {"+".join(opt) or "plain"} | energy {res[1][0]:.6f} (ridge 1e-8: {res[0][0]:.6f}) flux {res[1][1]:.6f}{num} | unknowns {use.sum()+nx} points {pts} min {ta/60:.1f} {(time.time()-t0)/60:.1f}',flush=True)
