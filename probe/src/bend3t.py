"""checks of the seen-bend length: 1/r^3 value against points; slopes and jets against differences; an endless bar's edge against R8EDG's plane numbers (F = 1/2); a many-faced ball"""
from way3 import *; import sys
def box(a, b, c): p = lambda x, y, z: (x*a, y*b, z*c); return [[p(1,-1,-1),p(1,1,-1),p(1,1,1),p(1,-1,1)],[p(-1,-1,-1),p(-1,-1,1),p(-1,1,1),p(-1,1,-1)],[p(-1,1,-1),p(-1,1,1),p(1,1,1),p(1,1,-1)],[p(-1,-1,-1),p(1,-1,-1),p(1,-1,1),p(-1,-1,1)],[p(-1,-1,1),p(1,-1,1),p(1,1,1),p(-1,1,1)],[p(-1,-1,-1),p(-1,1,-1),p(1,1,-1),p(1,-1,-1)]]
S = pieces([np.array(q, float) for q in box(1., .7, 1.3)])+(np.ones(6),); g = np.random.default_rng(3); X = g.normal(size=(400, 3))*1.6; X = X[(abs(X) > np.array([1.03, .73, 1.33])).any(1)]
u, w = np.polynomial.legendre.leggauss(300); T = np.zeros(len(X))
for q in range(6): P = S[0][q]; a, b = (P[1]-P[0])/2, (P[3]-P[0])/2; Y = P[0]+a+b+u[:, None, None]*a+u[None, :, None]*b; T += [((w[:, None]*w)*np.linalg.norm(np.cross(a, b))*((Y-x)**2).sum(-1)**-1.5).sum() for x in X]
I = np.zeros((10, len(X))); z0 = np.zeros(len(X)); flat3_(X, *S, z0, I); print('value', abs(I[0]/T-1).max())
f = lambda Y: (lambda I: (flat3_(Y, *S, z0, I), I)[1])(np.zeros((10, len(Y)))); h = 1e-5
for a in range(3): e = np.eye(3)[a]*h; D = (f(X+e)-f(X-e))/(2*h); print('slopes', abs(D[0]-I[1+a]).max()/abs(I[1+a]).max(), abs(D[1:4]-I[HI[a]]).max()/abs(I[4:]).max())
d = way(X, S)[0]; j = bend(X, S, d)
for a in range(3): e = np.eye(3)[a]*h; p, m = (bend(X+q*e, S, way(X+q*e, S)[0]) for q in (1, -1)); D = (p-m)/(2*h); print('ell jet, worst, middle', *(np.r_[abs(D[0]-j[1+a]).max(), np.median(abs(D[0]-j[1+a])), abs(D[1:4]-j[HI[a]]).max(), np.median(abs(D[1:4]-j[HI[a]]))].round(7)))
B = pieces([np.array(q, float) for q in box(1., 60., 1.)])+(np.ones(6),); sys.path.insert(0, '../p2'); sys.path.insert(0, '../../../r8edg/pub')
t = np.array([[1.02, 1.03], [1.2, .9], [1.3, 1.3], [.5, 1.1], [1.01, .97]]); x = np.c_[t[:, 0], 0*t[:, 0], t[:, 1]]; b3 = bend(x, B, way(x, B)[0])
try: import seen; q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float); print('bar ell', 2**-b3[0], 'plane', 2**-seen.bend(t, q)[2][0], 'jet dif', abs(b3[[1, 3, 4, 8, 6]]-seen.bend(t, q)[2][1:]).max(1))
except ImportError as e: print(e)
x = np.array([[2.0001, 0, 0], [0, 3., 0]]); print('ball ell, radius 2', 2**-bendball(x, np.zeros(3), 2.)[0])
