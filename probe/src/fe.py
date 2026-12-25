"""Plain velocity-pressure Stokes, Q2-Q1 on a graded tensor grid with the bodies cut out; pressure by conjugate gradients.
usage: fe.py scene G hmax dmin ratio"""
import sys, time, numpy as np, scipy.sparse as sp
from geo import *
try:
    import pypardiso
    class Fac:
        def __init__(s,A): s.A=sp.triu(A,format='csr'); s.p=pypardiso.PyPardisoSolver(mtype=2); s.p.factorize(s.A)
        def solve(s,b): return s.p.solve(s.A,b)
except Exception:
    from scipy.sparse.linalg import splu
    class Fac:
        def __init__(s,A): s.l=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0)
        def solve(s,b): return s.l.solve(b)
name, G, hmax, dmin, ratio = sys.argv[1], *map(float, sys.argv[2:6]); t0=time.time()
s = scene(name, G); g = [grade(c, hmax, min(dmin, G/2 if G else dmin), ratio) for c in breaks(s)]; ne = [len(x)-1 for x in g]
gp, gw = np.polynomial.legendre.leggauss(4); gp=(gp+1)/2; gw=gw/2
q2 = np.array([(1-gp)*(1-2*gp), 4*gp*(1-gp), gp*(2*gp-1)]); d2 = np.array([4*gp-3, 4-8*gp, 4*gp-1]); q1 = np.array([1-gp, gp])
M=(q2*gw)@q2.T; K=(d2*gw)@d2.T; P=(q1*gw)@q2.T; D=(q1*gw)@d2.T; m1=(q1*gw).sum(1)   # K/h, M h, P h, D (no h)
c = [(x[1:]+x[:-1])/2 for x in g]; el = np.argwhere(~insolid(s, c[0][:,None,None], c[1][None,:,None], c[2][None,None,:]))
h = np.array([np.diff(g[a])[el[:,a]] for a in range(3)]); n2=[2*k+1 for k in ne]; n1=[k+1 for k in ne]
loc2 = np.stack(np.meshgrid(*[range(3)]*3,indexing='ij'),-1).reshape(-1,3); loc1 = np.stack(np.meshgrid(*[range(2)]*3,indexing='ij'),-1).reshape(-1,3)
I2 = np.ravel_multi_index(tuple((2*el[:,None,a]+loc2[None,:,a]) for a in range(3)), n2)
I1 = np.ravel_multi_index(tuple((el[:,None,a]+loc1[None,:,a]) for a in range(3)), n1)
kr = lambda A,B_,C: np.kron(np.kron(A,B_),C)
def asm(vals, R, C, shape):
    nr,nc=R.shape[1],C.shape[1]; return sp.csr_matrix((vals.ravel(), (np.repeat(R,nc,1).ravel(), np.tile(C,(1,nr)).ravel())), shape=shape)
N2=int(np.prod(n2)); N1=int(np.prod(n1)); a,b,d=h
A = asm((b*d/a)[:,None,None]*kr(K,M,M)+(a*d/b)[:,None,None]*kr(M,K,M)+(a*b/d)[:,None,None]*kr(M,M,K), I2, I2, (N2,N2))
Bs = [asm((b*d)[:,None,None]*kr(D,P,P), I1,I2,(N1,N2)), asm((a*d)[:,None,None]*kr(P,D,P), I1,I2,(N1,N2)), asm((a*b)[:,None,None]*kr(P,P,D), I1,I2,(N1,N2))]
mp = np.bincount(I1.ravel(), ((a*b*d)[:,None]*np.kron(np.kron(m1,m1),m1)).ravel(), N1); pk = mp>0
x2 = [np.sort(np.concatenate([x,(x[1:]+x[:-1])/2])) for x in g]; X = np.stack(np.meshgrid(*x2,indexing='ij'),-1).reshape(-1,3)
used = np.zeros(N2,bool); used[I2.ravel()]=True
uD = np.zeros((N2,3)); fix = np.zeros(N2,bool); e=1e-9
for k in range(6):
    if s['walls'][k]: fix |= abs(X[:,k//2]-(s['L'][k//2] if k%2 else 0)) < e
for bod,v in zip(s['bodies'],s['vel']):
    for q in bod:
        w = np.all((X>q[:,0]-e)&(X<q[:,1]+e),1); fix|=w; uD[w]=v
if s['jet']:
    w = (abs(X[:,0]-s['jet'][0])<e)|(abs(X[:,0]-s['jet'][1])<e); uD[w,0]=jetprof(s,X[w,1],X[w,2])[0]
fr = used&~fix; F = Fac(A[fr][:,fr]); Bf=[Q[pk][:,fr] for Q in Bs]
load = np.zeros((N2,3))
if s['port']:   # unit pressure at z=0
    lo = el[:,2]==0; w1=(q2*gw).sum(1); L0=np.zeros(27); L0[loc2[:,2]==0]=np.kron(w1,w1)
    load[:,2] = np.bincount(I2[lo].ravel(), ((a*b)[lo][:,None]*L0).ravel(), N2)
ug = uD*(fix&used)[:,None]; rhs = (load-A@ug)[fr]; r0 = -sum(Bs[k]@ug[:,k] for k in range(3))[pk]
if not s['port']: print('net volume asked of the room', r0.sum())
V = np.stack([F.solve(rhs[:,k].copy()) for k in range(3)],1)
# min over u with B u = r0: S p = B A^-1 rhs - r0, u = V - A^-1 B' p
S = lambda p: sum(Bf[k]@F.solve(np.asarray(Bf[k].T@p)) for k in range(3))
r = sum(Bf[k]@V[:,k] for k in range(3))-r0; p = np.zeros(pk.sum()); m=mp[pk]; const = not s['port']
if const: r -= m*(r.sum()/m.sum())
z = r/m; q=z.copy(); rz=r@z; rz0=rz; it=0
while rz>1e-16*rz0 and it<800:
    y=S(q); al=rz/(q@y); p+=al*q; r-=al*y; z=r/m; rn=r@z; q=z+rn/rz*q; rz=rn; it+=1
u = ug.copy(); u[fr] += V-np.stack([F.solve(np.asarray(Bf[k].T@p)) for k in range(3)],1)
E = sum(u[:,k]@(A@u[:,k]) for k in range(3)); print(f'RESULT fe {name} G {G} hmax {hmax} dmin {dmin} ratio {ratio} | energy {E:.6f} flux {(load*u).sum():.6f} | cells {len(el)} unknowns {3*fr.sum()} pressures {pk.sum()} steps {it} min {(time.time()-t0)/60:.1f}', flush=True)
