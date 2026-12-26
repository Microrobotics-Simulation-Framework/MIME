"""square-root assembly: rows kept a lattice cell; the functions of one lattice place made orthonormal before the products are summed"""
import numpy as np, scipy.linalg as sl, scipy.sparse as sp
CUT=1e-12
def solve(sc,Q,mu,stiff,rdt,force=None,pin=None,uold=None,eig=False,ch=6000,cut=None):
    cut=cut or CUT
    bl=sc.names(); off={}; o=0
    for nme,k in bl: off[nme]=o; o+=k
    N1=sc.N1; cells=[]; b=np.zeros(o); A=np.zeros((o,o))
    for r,P in Q.items():
        for a in range(0,len(P),ch):
            X,w=P[a:a+ch,:2],P[a:a+ch,2]; ok=w>0; X,w=X[ok],w[ok]
            if not len(X): continue
            F=sc.fields(r,X); s=np.sqrt(w)[:,None]; f=np.zeros((len(X),2)) if force is None else force(X,r)
            if uold is not None: f=f+rdt*uold(r,X)
            R=[]; gx=[]
            for nme,ix,u in F:
                th=u[2]+u[5] if nme[0] in "pq" else None; R.append(np.stack([u[0]*np.sqrt(rdt)*s,u[1]*np.sqrt(rdt)*s,u[2]*np.sqrt(2*mu[r])*s,u[5]*np.sqrt(2*mu[r])*s,(u[3]+u[4])*np.sqrt(mu[r])*s,(th*np.sqrt(stiff[r])*s if th is not None and r else 0*u[0])],1)); l=u[0]*(f[:,:1]*w[:,None])+u[1]*(f[:,1:]*w[:,None])
                if pin is not None and pin[r] is not None and th is not None: l=l+th*(np.broadcast_to(pin[r](X) if callable(pin[r]) else pin[r],(len(X),))*w)[:,None]
                j=ix+off[nme] if ix is not None else np.full((len(X),1),off[nme]); np.add.at(b,j,l); gx.append(j)
            R=np.concatenate(R,2); G=np.concatenate(gx,1); od=np.argsort(G[:,0],kind="stable")
            for g in np.split(od,np.nonzero(np.diff(G[od,0]))[0]+1):
                c=R[g].reshape(-1,G.shape[1]); i=G[g[0]]
                if len(c)>2*len(i): c=np.linalg.qr(c,mode="r")
                cells.append((i,c)); A[np.ix_(i,i)]+=c.T@c
    dg=np.sqrt(np.diag(A)); k=np.nonzero(dg>1e-140)[0]; place=np.full(o,-1)
    nn=int((np.count_nonzero(A)+len(k))//2)
    for nme,m in bl:
        if m==N1: place[off[nme]:off[nme]+m]=np.arange(m)
    pl=np.where(place<0,N1+np.arange(o),place)[k]; od=np.argsort(pl,kind="stable"); I,J_,V_=[],[],[]; m=0; drop=0
    for g in np.split(od,np.nonzero(np.diff(pl[od]))[0]+1):
        g=k[g]; w,V=np.linalg.eigh(A[np.ix_(g,g)]/dg[g][:,None]/dg[g][None]); q=w>cut*w[-1]; drop+=int((~q).sum()); T=V[:,q]/np.sqrt(w[q])/dg[g][:,None]; nq=q.sum(); I.append(np.repeat(g,nq)); J_.append(np.tile(np.arange(m,m+nq),len(g))); V_.append(T.ravel()); m+=nq
    T=sp.csr_matrix((np.concatenate(V_),(np.concatenate(I),np.concatenate(J_))),(o,m)); A=np.zeros((m,m)); C=[]
    for i,c in cells: t=T[i]; j=np.unique(t.indices); c=c@t[:,j].toarray(); C.append((j,c)); A[np.ix_(j,j)]+=c.T@c
    Zs=[]
    for nme,_ in bl:
        if nme[0]=="p": z=np.zeros(o); z[off[nme]:off[nme]+N1]=dg[off[nme]:off[nme]+N1]**2; z=T.T@z; z/=np.linalg.norm(z); A+=np.outer(z,z); Zs.append(z)
    b_=b.copy(); b=T.T@b; res=dict(N=m,drop=drop,nnz=nn)
    if eig: e=sl.eigh(A,eigvals_only=True); res["lo"]=float(e[0]/e[-1])
    for rd in (1e-15,1e-14,1e-13,1e-12,1e-11,1e-10,1e-9,1e-8,1e-7):
        try: c=sl.cho_factor(A+np.diag(np.full(m,rd)),lower=True); break
        except np.linalg.LinAlgError: pass
    def mul(x):
        y=sum(z*(z@x) for z in Zs)+0*x
        for j,q in C: y[j]+=q.T@(q@x[j])
        return y
    x=sl.cho_solve(c,b); res["P0"]=float(b@x); its=0
    for _ in range(6): x=x+sl.cho_solve(c,b-mul(x))
    Ax=mul(x); res.update(ridge=rd,res=float(abs(b-Ax).max()/abs(b).max()),P=float(2*b@x-x@Ax)); return T@x,res
