"""unknowns and matrix entries (half) of the lattice form in an 8 x 8 room of m x m soft discs; share lists either one a body over the whole room, or cut at a reach (only to show the number)"""
import sys,numpy as np
def cnt(m,n,vol,sub=16,D=2.6):
    h=D*m/n; R=1.05; ce=[((i+.5)*D+.03,(j+.5)*D-.02) for i in range(m) for j in range(m)]; g=(np.arange(sub)+.5)/sub*h; act={}; cells=[]; bod=len(ce)
    for i in range(n):
        for j in range(n):
            X,Y=np.meshgrid(i*h+g,j*h+g); reg=np.full(X.shape,-1)
            for k,(a,b) in enumerate(ce): reg[(X-a)**2+(Y-b)**2<R*R]=k
            pl=[(i+a)*(n+3)+j+b for a in range(4) for b in range(4)]
            for r in np.unique(reg):
                L=["b"]
                if r>=0: L+=[("k",r),("s",r)]+([("v",r)] if vol else [])
                else: L+=[("L",1),("L",2)]+[("s",q) for q in range(bod)]
                cells.append([(l,p) for l in L for p in pl])
    ids={}; S=[np.array([ids.setdefault(z,len(ids)) for z in c]) for c in cells]; N=len(ids); import scipy.sparse as sp
    G=sp.csr_matrix((np.ones(sum(map(len,S))),(np.repeat(np.arange(len(S)),[len(s) for s in S]),np.concatenate(S))),(len(S),N)); A=G.T@G; return N,(A.nnz+N)//2
if __name__=="__main__":
    for m in (1,2,3,4,5):
        for q in (1,2):
            n=round(2.6*m*q); N,z=cnt(m,n,True); A=n*n; print("COUNT L bodies",m*m,"cell %.3f"%(2.6*m/n),"unknowns",N,"entries",z,"a cell %.1f %.0f"%(N/A,z/A),flush=True)
