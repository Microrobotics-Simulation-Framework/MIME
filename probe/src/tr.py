"""Body-fitted spectral elements on nested closed curves (velocity Q_p, pressure Q_{p-2}); layers blended linearly between curves."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from numpy.polynomial.legendre import leggauss, Legendre
def gll(p):
    x=np.r_[-1,np.sort(Legendre.basis(p).deriv().roots().real),1]; return x
def lag(x,y):
    """values and derivatives at y of the Lagrange functions on x"""
    n=len(x); V=np.ones((len(y),n)); D=np.zeros((len(y),n)); w=np.array([1/np.prod(x[i]-np.delete(x,i)) for i in range(n)])
    for i in range(n):
        o=np.delete(x,i); f=y[:,None]-o; V[:,i]=w[i]*np.prod(f,1); D[:,i]=w[i]*sum(np.prod(np.delete(f,k,1),1) for k in range(n-1))
    return V,D
def solve(curves,sb,tb,mu,K,load,p=8,wall=True,ng=None):
    """curves[k](t) complex, k=0 skeleton (inside), last = wall. sb[k]: breaks in [0,1] of layer k (between curves k and k+1). mu,K lists a layer (K None = keeps volume). load(x,y,k) -> fx, fy, p0"""
    g=gll(p); ng=ng or p+2; qx,qw=leggauss(ng); V,D=lag(g,qx); pg=leggauss(p-1)[0]; Vp,_=lag(pg,qx)
    E=[]; lay=[]
    for k in range(len(curves)-1):
        for a,b in zip(sb[k][:-1],sb[k][1:]):
            for c,d in zip(tb[:-1],tb[1:]):
                s=(a+b)/2+(b-a)/2*g; t=(c+d)/2+(d-c)/2*g; z0,z1=curves[k](t),curves[k+1](t); E.append(z0[None]*(1-s[:,None])+z1[None]*s[:,None]); lay.append(k)
    E=np.array(E); lay=np.array(lay); ne=len(E); m=(p+1)**2; Z=E.reshape(-1); key=np.round(np.c_[Z.real,Z.imag]*1e10).astype(np.int64)
    # merge equal nodes (tolerant to rounding at the cut)
    from scipy.spatial import cKDTree
    T=cKDTree(np.c_[Z.real,Z.imag]); pr=T.query_pairs(1e-12,output_type="ndarray"); G=sp.coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),(len(Z),len(Z))) if len(pr) else sp.coo_matrix((len(Z),len(Z)))
    nn,idx=sp.csgraph.connected_components(G,False) if len(pr) else (len(Z),np.arange(len(Z))); idx=idx.reshape(ne,m)
    N0=np.kron(V,V); Ns=np.kron(D,V); Nt=np.kron(V,D); NP=np.kron(Vp,Vp); W=np.kron(qw,qw); mp=(p-1)**2
    bd=np.zeros(nn,bool); zn=np.zeros(nn,complex); zn[idx.ravel()]=Z
    last=[e for e in range(ne) if lay[e]==len(curves)-2]; q=len(tb)-1; L=last[-q:]
    for e in L: bd[idx[e].reshape(p+1,p+1)[-1]]=True
    I,Jj,X=[],[],[]; b=np.zeros(2*nn+ne*mp); info=[]
    for e in range(ne):
        z=E[e].reshape(-1); xs,xt=Ns@z,Nt@z; J=xs.real*xt.imag-xs.imag*xt.real; w=W*np.abs(J); Nx=(Ns*xt.imag[:,None]-Nt*xs.imag[:,None])/J[:,None]; Ny=(-Ns*xt.real[:,None]+Nt*xs.real[:,None])/J[:,None]
        k=lay[e]; u=mu[k]; A=Nx.T*w@Nx; B=Ny.T*w@Ny; C=Nx.T*w@Ny; M=np.block([[u*(2*A+B),u*C.T],[u*C,u*(2*B+A)]]); dv=np.c_[Nx,Ny]
        i=np.r_[idx[e],idx[e]+nn]; KK=K[k]
        if KK is not None and KK<1e3*u: M=M+KK*(dv.T*w@dv); jp=None
        zz=N0@z; f=load(zz.real,zz.imag,k); np.add.at(b,i,np.r_[N0.T@(w*f[0]),N0.T@(w*f[1])]+dv.T@(w*f[2]))
        I.append(np.repeat(i,2*m)); Jj.append(np.tile(i,2*m)); X.append(M.ravel()); j=2*nn+e*mp+np.arange(mp); Mp=NP.T*w@NP
        if KK is not None and KK<1e3*u: I.append(j); Jj.append(j); X.append(np.ones(mp))
        else:
            R=-(NP.T*w@dv); I+= [np.repeat(j,2*m),np.tile(i,mp),np.repeat(j,mp)]; Jj+=[np.tile(i,mp),np.repeat(j,2*m),np.tile(j,mp)]; X+=[R.ravel(),R.ravel(),(-Mp/(KK or 1e12*u)).ravel()]
        info.append((i,dv,w,u,A,B,C,k))
    n=len(b); A_=sp.coo_matrix((np.concatenate(X),(np.concatenate(I),np.concatenate(Jj))),(n,n)).tocsr(); fr=np.ones(n,bool); fr[:nn][bd]=0; fr[nn:2*nn][bd]=0; f=np.nonzero(fr)[0]; A_=A_[f][:,f].tocsc()
    dg=np.sqrt(np.maximum(np.abs(A_.diagonal()),1e-30)); lu=sla.splu(A_); x=lu.solve(b[f])
    for _ in range(3): x+=lu.solve(b[f]-A_@x)
    y=np.zeros(n); y[f]=x; P=float(b@y); vis=np.zeros(len(mu)); div=np.zeros(len(mu))
    for i,dv,w,u,A,B,C,k in info:
        a=y[i[:m]]; c=y[i[m:]]; vis[k]+=u*(2*a@A@a+a@B@a+2*c@B@c+c@A@c+2*c@C@a); div[k]+=w@(dv@y[i])**2
    return dict(P=P,vis=vis,div=div,ndof=n,y=y,zn=zn,nn=nn)
