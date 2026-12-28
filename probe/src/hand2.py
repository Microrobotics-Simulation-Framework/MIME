"""Second program for one or two unit balls moving along the axis of a round room (radius R, centre 0), full flow equations, viscosity 1.
Both balls are meshed (no mirror plane): a block between the balls and a block round them. Squares, quadratic speeds, linear pressures that jump between
cells, first-order implicit steps on a mesh that moves with the balls; steps dt and dt/2 are joined by the reader.
python hand2.py OUT.npz key=value ...   kind=pair|ball  g0 (gap at t = 0)  rho  T  dt  n (size)  carry  U (closing speed of the gap)  rest=1: slow flow at g0"""
import sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
a = dict(kind='pair', g0='.96', rho='100', T='1.05', dt='.0125', n='1', carry='1', U='1', R='3', rest='0', T0='.4')
for q in sys.argv[2:]:
    k, v = q.split('='); assert k in a, k; a[k] = v
f = lambda k: float(a[k]); R, rho, U, T0, carry, q = f('R'), f('rho'), f('U'), f('T0'), f('carry'), f('n'); pair = a['kind'] == 'pair'
A1 = np.radians(50.)
def grade(n, s, both=True):
    """2n+1 places in 0..1, close together at 0 (and 1); s: strength"""
    x = np.linspace(0, 1, 2*n+1); return (np.tanh(s*(2*x-1))/np.tanh(s)+1)/2 if both else np.expm1(s*x)/np.expm1(s)
nr, na, ny, nb = [int(round(k*q)) for k in ((16, 14, 6, 12) if pair else (20, 28, 0, 0))]        # round the balls: outward, along each ball; between: across, along
def block(P):
    """nodes (J, I, 2) -> numbering is done by place in topology"""
    return P
def shape(g):
    """nodes of the blocks at gap g"""
    eta = grade(nr, 1.7)[:, None, None]
    if not pair:
        z = R-1-g; th = np.linspace(0, np.pi, 2*na+1); s, c = np.sin(th), -np.cos(th); s[[0, -1]] = 0; I = np.stack([s, z+c], -1)
        L = -z*c+np.sqrt(R*R-z*z*s*s); return [I+eta*(np.stack([L*s, z+L*c], -1)-I)]
    c = 1+g/2; al = np.linspace(0, A1, 2*nb+1); lo = np.stack([np.sin(al), -c+np.cos(al)], -1); hi = lo*[1, -1]; y = grade(ny, 1.)[:, None, None]; G = lo+y*(hi-lo)
    t = np.linspace(0, np.pi-A1, 2*na+1); s = np.sin(t); s[0] = 0; low = np.stack([s, -c-np.cos(t)], -1); edge = G[:, -1]
    I = np.concatenate([low, edge[1:-1], (low*[1, -1])[::-1]]); Th = np.radians(68.); o = np.concatenate([np.linspace(0, Th, 2*na+1), (Th+(np.pi-2*Th)*grade(ny, 1.))[1:-1], np.pi-np.linspace(0, Th, 2*na+1)[::-1]])
    W = R*np.stack([np.sin(o), -np.cos(o)], -1); W[[0, -1], 0] = 0; return [G, I+eta*(W-I)]
B = shape(f('g0')); num = [np.arange(b.shape[0]*b.shape[1]).reshape(b.shape[:2]) for b in B]
if pair:                                                         # the edge of the block between belongs to both
    k = 0; num[0] = np.arange(num[0].size).reshape(num[0].shape); m = -np.ones_like(num[1]); m[0, 2*na:2*na+2*ny+1] = num[0][:, -1]; o = m < 0; m[o] = num[0].size+np.arange(o.sum()); num[1] = m
N = max(k.max() for k in num)+1
def nodes(g):
    P = np.empty((N, 2))
    for b, k in zip(shape(g), num): P[k] = b
    return P
E = np.array([[k[2*j+v, 2*i+w] for v in range(3) for w in range(3)] for k in num for j in range(k.shape[0]//2) for i in range(k.shape[1]//2)]); ne = len(E)
O = num[-1]
if pair: low = np.unique(np.r_[num[0][0], O[0, :2*na+1]]); up = np.unique(np.r_[num[0][-1], O[0, 2*na+2*ny:]]); axis = np.unique(np.r_[num[0][:, 0], O[:, 0], O[:, -1]])
else: up = O[0]; low = up[:0]; axis = np.unique(np.r_[O[:, 0], O[:, -1]])
wall = O[-1]; x, w = np.polynomial.legendre.leggauss(4)
S = lambda x: np.stack([x*(x-1)/2, 1-x*x, x*(x+1)/2], -1); D = lambda x: np.stack([x-.5, -2*x, x+.5], -1)
Y, X = np.meshgrid(x, x, indexing='ij'); Y, X = Y.ravel(), X.ravel(); w = np.outer(w, w).ravel()
ph = np.einsum('qi,qj->qij', S(Y), S(X)).reshape(-1, 9); dp = np.stack([np.einsum('qi,qj->qij', S(Y), D(X)), np.einsum('qi,qj->qij', D(Y), S(X))], 1).reshape(-1, 2, 9); ps = np.stack([1+0*X, X, Y], -1)
np_ = 3*ne; ND = 2*N+np_; dof = np.concatenate([E, E+N, 2*N+np.arange(np_).reshape(-1, 3)], 1); I = np.repeat(dof, 21, 1).ravel(); J = np.tile(dof, (1, 21)).ravel()
told = np.unique(np.r_[up, low, wall, axis, np.r_[up, low, wall]+N, 2*N]); free = np.setdiff1d(np.arange(ND), told)
def system(P, m, old, adv):
    """m (u - old) + rho adv.grad u - div(2 D u) + grad p = 0"""
    Q = P[E]; Jc = np.einsum('qkj,ejx->eqkx', dp, Q); de = Jc[..., 0, 0]*Jc[..., 1, 1]-Jc[..., 0, 1]*Jc[..., 1, 0]; assert (de*np.sign(de[:, :1])).min() > 0, 'folded'
    g = np.einsum('eqxk,qkj->eqxj', np.linalg.inv(Jc), dp); r = Q[..., 0]@ph.T; W = 2*np.pi*abs(de)*w*r; pr = ph[None]/r[..., None]; v = np.einsum('qj,ejx->eqx', ph, adv[E]); C = np.einsum('eqx,eqxj->eqj', v, g)
    k = lambda F, H: np.einsum('eqi,eqj->eij', W[..., None]*F, H, optimize=True); p9 = np.broadcast_to(ph, C.shape); M = k(p9, p9); K = np.zeros((ne, 21, 21)); T = m*M+rho*k(p9, C); gr, gz = g[:, :, 0], g[:, :, 1]; rr, zz = k(gr, gr), k(gz, gz)
    K[:, :9, :9] = T+2*rr+zz+2*k(pr, pr); K[:, 9:18, 9:18] = T+rr+2*zz; K[:, :9, 9:18] = k(gz, gr); K[:, 9:18, :9] = k(gr, gz); q3 = np.broadcast_to(ps, C.shape[:2]+(3,))
    K[:, :9, 18:] = -k(gr+pr, q3); K[:, 9:18, 18:] = -k(gz, q3); K[:, 18:, :18] = K[:, :18, 18:].transpose(0, 2, 1); b = np.zeros(ND); h = m*np.einsum('eij,ejx->eix', M, old[E]); np.add.at(b, E, h[..., 0]); np.add.at(b, E+N, h[..., 1]); return sp.csr_matrix((K.ravel(), (I, J)), shape=(ND, ND)), b
def solve(A, b, V):
    s = np.zeros(ND); s[up+N] = V; s[low+N] = -V; r = b-A@s; s[free] = sl.splu(A[free][:, free].tocsc(), permc_spec='COLAMD').solve(r[free]); F = A@s-b; return np.stack([s[:N], s[N:2*N]], 1), F[up+N].sum(), F[low+N].sum()
way = lambda t: (t/2-T0/(2*np.pi)*np.sin(np.pi*t/T0), np.sin(np.pi*t/T0/2)**2) if t < T0 else (t-T0/2, 1.)
c0 = time.time(); g0 = f('g0'); half = .5 if pair else 1.; sg = -1. if pair else 1.                    # the upper ball closes downward in a pair, upward to the wall alone
if a['rest'] == '1':
    P = nodes(g0); u, F, G = solve(*system(P, 0., np.zeros((N, 2)), np.zeros((N, 2))), sg*half*U); print('rest gap', g0, 'force', F, G, 'over speed', F/(sg*half*U), 'cells', ne, 'sec %.1f' % (time.time()-c0)); np.savez(sys.argv[1], F=F, G=G); sys.exit()
n = int(round(f('T')/f('dt'))); dt = f('dt'); P = nodes(g0); u = np.zeros((N, 2)); ub = u; out = []; Jm = 0.
for i in range(1, n+1):
    s, v = way(i*dt); Pn = nodes(g0-U*s); wm = (Pn-P)/dt; V = sg*half*U*v; us = 2*u-ub if i > 1 else u; us = us.copy(); us[up] = [0, V]; us[low] = [0, -V]
    un, F, G = solve(*system(Pn, rho/dt, u, carry*us-wm), V); Jm += F*dt; out.append((i*dt, g0-U*s, V, F, G, Jm)); P, ub, u = Pn, u, un
o = np.array(out); np.savez(sys.argv[1], t=o[:, 0], gap=o[:, 1], V=o[:, 2], F=o[:, 3], G=o[:, 4], J=o[:, 5], cells=ne); print(' '.join('%s=%s' % k for k in a.items()), 'cells', ne, 'sec %.0f' % (time.time()-c0)); print(np.round(o[::max(1, n//21)], 4))
