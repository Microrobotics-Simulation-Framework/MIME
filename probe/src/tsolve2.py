import numpy as np, scipy.sparse as sp, form3 as f, time, resource
n=(18,14,14); r=np.random.default_rng(0); D=[sp.diags([r.uniform(.2,1,m) for _ in range(7)],range(-3,4),shape=(m,m)) for m in n]; B=sp.kron(sp.kron(*D[:2]),D[2]).tocsr(); B=sp.kron(B,np.ones((3,3))).tocsr(); B=B.maximum(B.T); A=B+sp.diags(np.asarray(B.sum(1)).ravel()); d=1/np.sqrt(A.diagonal()); A=(sp.diags(d)@A@sp.diags(d)).tocsr(); T=sp.triu(A).tocsr(); T.sort_indices(); b=r.normal(size=(A.shape[0],3)); print(A.shape,T.nnz)
for s in (False,True):
    t=time.time(); L=f.Direct(T,s,1e-5); x=L(b); print(s, np.abs(A@x-b).max(), L.nnz, L.gib, round(time.time()-t,1), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20); L.free()
