import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Ro
def f_faces(A,N):  # normals N (m,3), areas
    A=A/A.sum()
    return lambda Q: float((A[:,None]*(N@Q)**4).sum())
def box(a,b,c): return np.array([b*c,c*a,a*b],float),np.eye(3)
def ell(a,b,c,n=40):
    ct,w=np.polynomial.legendre.leggauss(n);p=np.arange(2*n)*np.pi/n
    s=np.sqrt(1-ct**2);e=np.stack([(s[:,None]*np.cos(p)).ravel(),(s[:,None]*np.sin(p)).ravel(),np.repeat(ct,2*n)],1)
    d=np.array([1/a,1/b,1/c]);v=e*d;l=np.linalg.norm(v,axis=1);return np.repeat(w,2*n)*l,v/l[:,None]
rng=np.random.default_rng(0);S=Ro.random(60,random_state=1).as_rotvec()
def canon(Q): # lattice up to relabel/sign: same lattice
    return Q
def dist(P,Q): # angle between two lattices (cube group)
    from itertools import permutations,product
    best=9
    for p in permutations(range(3)):
        for s in product((1,-1),repeat=3):
            G=np.zeros((3,3));G[range(3),p]=s
            if np.linalg.det(G)<0: continue
            c=(np.trace(P.T@Q@G)-1)/2;best=min(best,np.degrees(np.arccos(np.clip(c,-1,1))))
    return best
def mins(A,N):
    f=f_faces(A,N);g=lambda v:f(Ro.from_rotvec(v).as_matrix());R=[]
    for v in S:
        r=minimize(g,v,method="BFGS",options=dict(gtol=1e-9));R.append((r.fun,Ro.from_rotvec(r.x).as_matrix()))
    R.sort(key=lambda r:r[0]);m=R[0][0];U=[]
    loc=sorted({round(r[0],5) for r in R})
    for v,Q in R:
        if v<m+1e-7 and all(dist(Q,q)>.2 for q in U):U.append(Q)
    return m,U,loc,f
FIX=np.array([[1,2,2],[2,1,-2],[2,-2,1]])/3.
if np.linalg.det(FIX)<0: FIX[:,2]*=-1
MIR=[np.diag(d) for d in ([1,1,1],[-1,1,1],[1,-1,1],[1,1,-1])]
if __name__=="__main__":
    prev=None
    for nm,s in [("box 2x1.6x1.2",(1,.8,.6)),("cube",(1,1,1)),("near cube 1.02",(1.02,1,1)),("near cube 1,1,1.02",(1,1,1.02)),("near .98",(1,1,.98)),("rod 4:1:1",(4,1,1)),("plate 10:8:1",(1,.8,.1)),("plate sq",(1,1,.1)),("rod 4:1:.8",(4,1,.8)),("2:1:1",(2,1,1)),("1.3",(1.3,1,1)),("1.1",(1.1,1,1))]:
        A,N=box(*s);m,U,loc,f=mins(A,N)
        o=[f(q@FIX) if 0 else f(FIX) for q in (1,)]
        rnd=[f(Ro.random(random_state=i).as_matrix()) for i in range(200)]
        print(nm,"min %.4f"%m,"n minima",len(U),"local values",loc[:6],"| level",round(f(np.eye(3)),3),"fixed %.4f"%f(FIX),"upright.4 %.3f"%f(Ro.from_rotvec([0,0,.4]).as_matrix()),"random mean %.3f max %.3f"%(np.mean(rnd),max(rnd)))
        print("   first:",np.round(np.abs(U[0]),2).tolist())
