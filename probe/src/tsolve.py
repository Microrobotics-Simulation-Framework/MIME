import numpy as np, scipy.sparse as sp, form3 as f
n=2000; r=np.random.default_rng(0); B=sp.random(n,n,.003,random_state=1,format='csr'); A=(B@B.T+sp.identity(n)*.1).tocsr(); d=1/np.sqrt(A.diagonal()); A=sp.diags(d)@A@sp.diags(d); T=sp.triu(A).tocsr(); T.sort_indices(); b=r.normal(size=(n,3))
for s in (False,True):
    L=f.Direct(T,s,1e-5); x=L(b); print(s, np.abs(A@x-b).max(), L.nnz, L.gib)
lab=np.r_[np.zeros(700,int),np.full(1300,100)]; 
for p in (1,2,3): S=f.Steps(T,lambda z:A@z,lab,dict(prec=p,plift=1e-5,tol=1e-8,most=300)); x=S(b); print(p,np.abs(A@x-b).max(),S.hist)
