"""Finned screw (rod with round ends, one smooth fin) turning at speed 1 about the axis of a round tube with round ends, solved in the screw's own frame,
where nothing moves: full flow equations, viscosity 1, density rho, lab speeds written on turning axes: rho (du/dt + e x u + (u - e x x).grad u) = -grad p + div 2 D(u).
Fitted bricks: round (cells about the axis), along (tube part and round ends), outward. Quadratic speeds, linear pressures that jump between cells, taken out cell by
cell with a large weight and corrected until the volume holds. Rubbing implicit (one factor), carrying by two old steps, second order in time.
python helix.py OUT.npz key=value ...    rho dt T  nf nz nc nr (cells round, along the tube part, along each round end, outward)  p  gam  rest=1
Values: torque and thrust on the fluid (outside force), flow = mean over |z| < 1.5 of the flow through r < 1.7, their running sums in time."""
import sys, time, resource
import numpy as np
import scipy.sparse as sp
from pypardiso import PyPardisoSolver

a = dict(rho='10', dt='.0125', T='1', nf='16', nz='16', nc='3', nr='5', p='4', gam='1e5', rest='0', out='1', carry='1', grade='1.3', stop='1e-8')
for q in sys.argv[2:]:
    k, v = q.split('=')
    assert k in a, k
    a[k] = v
f = lambda k: float(a[k])
i_ = lambda k: int(a[k])
r0, H, pitch, l, R = .6, 1.1, 3., 3., 2.
rho, dt, T, p, gam = f('rho'), f('dt'), f('T'), i_('p'), f('gam')
nf, nz, nc, nr = i_('nf'), i_('nz'), i_('nc'), i_('nr')
t0 = time.time()
# nodes: s along (south pole, end, tube, end, north pole), j round, k outward
ns = 2 * (nz + 2 * nc) + 1
nj, nk = 2 * nf, 2 * nr + 1
psi = np.r_[np.linspace(0, np.pi / 2, 2 * nc + 1), np.full(2 * nz - 1, np.pi / 2), np.linspace(np.pi / 2, np.pi, 2 * nc + 1)]
zf = np.r_[np.full(2 * nc, -l), np.linspace(-l, l, 2 * nz + 1), np.full(2 * nc, l)]
ph = 2 * np.pi * np.arange(nj) / nj
g = f('grade')
eta = (np.tanh(g * np.linspace(-1, 1, nk)) / np.tanh(g) + 1) / 2
top = lambda z, th: r0 + H * (1 - (z / l) ** 4) ** 2 * ((1 + np.cos(th - 2 * np.pi * z / pitch)) / 2) ** p
S, J, K = np.meshgrid(np.arange(ns), np.arange(nj), np.arange(nk), indexing='ij')
rb = top(zf[S], ph[J])
r = rb + eta[K] * (R - rb)
sn, cs = np.sin(psi[S]), -np.cos(psi[S])
sn[[0, -1]] = 0
P = np.stack([r * sn * np.cos(ph[J]), r * sn * np.sin(ph[J]), zf[S] + r * cs], -1).reshape(-1, 3)
num = np.arange(ns * nj * nk).reshape(ns, nj, nk)
num[0], num[-1] = num[0, :1], num[-1, :1]                       # the poles: one node for all angles
used, num = np.unique(num, return_inverse=True)
num = num.reshape(ns, nj, nk)
P = P[used]
N = len(P)
E = np.array([[num[2 * s + x, (2 * j + y) % nj, 2 * k + z] for x in range(3) for y in range(3) for z in range(3)] for s in range((ns - 1) // 2) for j in range(nf) for k in range(nr)])
ne = len(E)
body, wall = np.unique(num[:, :, 0]), np.unique(num[:, :, -1])
x1, w1 = np.polynomial.legendre.leggauss(4)
L = np.stack([x1 * (x1 - 1) / 2, 1 - x1 * x1, x1 * (x1 + 1) / 2], -1)
D = np.stack([x1 - .5, -2 * x1, x1 + .5], -1)
kr = lambda A, B, C: np.einsum('ai,bj,ck->abcijk', A, B, C).reshape(64, 27)
F0 = kr(L, L, L)
dF = np.stack([kr(D, L, L), kr(L, D, L), kr(L, L, D)], 1)
W0 = np.einsum('a,b,c->abc', w1, w1, w1).ravel()
XI = np.stack(np.meshgrid(x1, x1, x1, indexing='ij'), -1).reshape(-1, 3)
PS = np.column_stack([np.ones(64), XI])
Jc = np.einsum('qkj,ejx->eqkx', dF, P[E])
det = np.linalg.det(Jc)
assert (det * np.sign(det[:, :1])).min() > 0, 'folded'
W = abs(det) * W0
G = np.einsum('eqxk,qkj->eqxj', np.linalg.inv(Jc), dF)
XQ = np.einsum('qj,ejx->eqx', F0, P[E])
del Jc
vol = W.sum()
B = np.einsum('eq,qa,eqxj->eajx', W, PS, G, optimize=True).reshape(ne, 4, 81)          # integral of (pressure function) x div
Mi = np.linalg.inv(np.einsum('eq,qa,qb->eab', W, PS, PS))
MB = Mi @ B
dof = (3 * E[:, :, None] + np.arange(3)).reshape(ne, 81)
told = np.unique((3 * np.r_[body, wall][:, None] + np.arange(3)).ravel())
free = np.setdiff1d(np.arange(3 * N), told)
new = -np.ones(3 * N, int)
new[free] = np.arange(len(free))


def local(c0, part):
    """(e, 81, 81): mass times rho c0, rubbing, volume weight"""
    g, w = G[part], W[part]
    n = len(w)
    M = np.einsum('eq,qi,qj->eij', w, F0, F0, optimize=True) * rho * c0
    A = np.zeros((n, 27, 3, 27, 3))
    wg = w[:, :, None, None] * g
    lap = np.einsum('eqxi,eqxj->eij', wg, g, optimize=True) + M
    for x in range(3):
        A[:, :, x, :, x] += lap
        for y in range(3):
            A[:, :, x, :, y] += np.einsum('eqi,eqj->eij', wg[:, :, y], g[:, :, x], optimize=True)
    return A.reshape(n, 81, 81)


def matrix(c0):
    """upper half of the matrix of the free speeds, added up piece by piece"""
    tot = None
    for s in range(0, ne, 500):
        q = slice(s, s + 500)
        A = local(c0, q) + gam * np.einsum('eai,eaj->eij', B[q], MB[q], optimize=True)
        I = new[dof[q]]
        r_, c_ = np.repeat(I[:, :, None], 81, 2), np.repeat(I[:, None, :], 81, 1)
        k = (r_ >= 0) & (c_ >= r_)
        m = sp.csr_matrix((A[k], (r_[k], c_[k])), shape=(len(free),) * 2)
        tot = m if tot is None else tot + m
    return tot


def apply(u, c0):
    """rows of all speeds: (rho c0 mass + rubbing) u, cell by cell from the points"""
    ue = u[E]
    gu = np.einsum('eqxj,ejc->eqxc', G, ue, optimize=True)                               # d_x u_c
    s = (gu + gu.transpose(0, 1, 3, 2)) * W[..., None, None]
    y = np.einsum('eqxc,eqxj->ejc', s, G, optimize=True)
    if c0:
        y += rho * c0 * np.einsum('eq,qj,eqc->ejc', W, F0, np.einsum('qj,ejc->eqc', F0, ue, optimize=True), optimize=True)
    return y


def load(old, us):
    """old: sum of old speeds with their step weights; us: carrying speed; minus rho (old + e x u + (u - e x x).grad u)"""
    v = np.einsum('qj,ejc->eqc', F0, us[E], optimize=True)
    o = np.einsum('qj,ejc->eqc', F0, old[E], optimize=True)
    if f('carry'):
        rel = v * (f('carry') == 1)                              # carry=2: old flow stands still in the room (only the turning of the axes is left)
        rel[..., 0] += XQ[..., 1]
        rel[..., 1] -= XQ[..., 0]
        gu = np.einsum('eqxj,ejc->eqxc', G, us[E], optimize=True)
        o = o + np.einsum('eqx,eqxc->eqc', rel, gu)
        o[..., 0] -= v[..., 1]
        o[..., 1] += v[..., 0]
    return -rho * np.einsum('eq,qj,eqc->ejc', W, F0, o, optimize=True)


def gather(y):
    return np.bincount(dof.ravel(), y.reshape(-1), 3 * N)


class Fac:
    def __init__(self, c0):
        self.c0, self.A = c0, matrix(c0)
        self.s = PyPardisoSolver(mtype=2)
        self.s.factorize(self.A)

    def solve(self, b, u, pr):
        """b (e, 27, 3): loads; u: speeds with the told ones right; pr (e, 4)"""
        for k in range(12):
            y = apply(u, self.c0) - b - np.einsum('eaj,ea->ej', B, pr, optimize=True).reshape(ne, 27, 3)
            dv = np.einsum('eaj,ej->ea', MB, u[E].reshape(ne, 81), optimize=True)
            rr = -(gather(y) + gather(gam * np.einsum('eaj,ea->ej', B, dv, optimize=True)))[free]
            d = self.s.solve(self.A, rr)
            v = u.ravel().copy()
            v[free] += d
            u = v.reshape(-1, 3)
            dv = np.einsum('eaj,ej->ea', MB, u[E].reshape(ne, 81), optimize=True)
            pr = pr - gam * dv
            big = np.sqrt(np.einsum('ea,eab,eb->', dv, np.linalg.inv(Mi), dv))
            if big < f('stop'):
                break
        y = gather(apply(u, self.c0) - b - np.einsum('eaj,ea->ej', B, pr, optimize=True).reshape(ne, 27, 3)).reshape(-1, 3)
        F = y[body]
        return u, pr, np.r_[F.sum(0), np.cross(P[body], F).sum(0)], (k + 1, big)


# flow through r < 1.7: minus the flow through the ring 1.7 < r < 2
def ringpoints():
    z, wz = np.polynomial.legendre.leggauss(24)
    q, wq = np.polynomial.legendre.leggauss(8)
    q, wq = 1.85 + .15 * q, .15 * wq
    m = 4 * nf + 1
    th = 2 * np.pi * np.arange(m) / m
    Z, Q, TH = [v.ravel() for v in np.meshgrid(1.5 * z, q, th, indexing='ij')]
    w = (wz[:, None, None] / 2 * (wq * q)[:, None] * np.full(m, 2 * np.pi / m)).ravel()
    X = np.stack([Q * np.cos(TH), Q * np.sin(TH), Z], -1)
    zs = (Z + l) / (2 * l) * nz
    s = np.minimum(zs.astype(int), nz - 1)
    j = np.minimum((TH / (2 * np.pi) * nf).astype(int), nf - 1)
    et = (Q - top(Z, TH)) / (R - top(Z, TH))
    k = np.clip(np.searchsorted(eta[::2], et) - 1, 0, nr - 1)
    xi = np.stack([2 * (zs - s) - 1, 2 * (TH / (2 * np.pi) * nf - j) - 1, 2 * (et - eta[2 * k]) / (eta[2 * k + 2] - eta[2 * k]) - 1], -1)
    e = ((s + nc) * nf + j) * nr + k
    l3 = lambda x: np.stack([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2], -1)
    d3 = lambda x: np.stack([x - .5, -2 * x, x + .5], -1)
    for _ in range(20):                                          # the place inside the cell, by Newton steps
        a_, b_, c_ = [l3(xi[:, i]) for i in range(3)]
        da, db, dc = [d3(xi[:, i]) for i in range(3)]
        sh = np.einsum('ni,nj,nk->nijk', a_, b_, c_).reshape(len(xi), 27)
        dd = np.stack([np.einsum('ni,nj,nk->nijk', *t).reshape(len(xi), 27) for t in ((da, b_, c_), (a_, db, c_), (a_, b_, dc))], 1)
        res = X - np.einsum('nj,njx->nx', sh, P[E[e]])
        xi = xi + np.linalg.solve(np.einsum('nkj,njx->nxk', dd, P[E[e]]), res[..., None])[..., 0]
    out = abs(xi).max() - 1
    return e, sh, w, abs(res).max(), out


re_, rsh, rw, rerr, rout = ringpoints()
flow = lambda u: -rw @ np.einsum('nj,nj->n', rsh, u[E[re_]][..., 2])
mem = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
u = np.zeros((N, 3))
u[body] = np.stack([-P[body, 1], P[body, 0], 0 * P[body, 0]], -1)
pr = np.zeros((ne, 4))
print('cells', ne, 'free speeds', len(free), 'volume %.5f' % vol, 'ring points off %.1e, outside their cell %.2f' % (rerr, rout), 'set %.0f s' % (time.time() - t0), flush=True)
fac = Fac(0.)
u, pr, Q, it = fac.solve(np.zeros((ne, 27, 3)), u, pr)
print('slow: torque %.4f thrust %.4f flow %.5f  sideways %.1e' % (Q[5], Q[2], flow(u), abs(Q[[0, 1, 3, 4]]).max()), it, 'mem %.2f GiB, %.0f s' % (mem(), time.time() - t0), flush=True)
rows = [(0., Q[5], Q[2], flow(u), 0., 0., Q[0], Q[1])]
slow = Q
fac.s.free_memory(everything=True)
if a['rest'] != '1':
    n = int(round(T / dt))
    fac = Fac(1 / dt)
    ub, Js = u, np.zeros(2)
    first = None
    for i in range(1, n + 1):
        if i == 2:
            fac.s.free_memory(everything=True)
            fac = Fac(1.5 / dt)
        if i == 1:                                               # one plain first-order step, carrying looked at twice (old speeds, then the new)
            v, q, Q, it = fac.solve(load(-u / dt, u), u, pr)
            v, q, Q, it = fac.solve(load(-u / dt, v), v, q)
            Js += dt * Q[[5, 2]]
        else:
            v, q, Q, it = fac.solve(load((-2 * u + .5 * ub) / dt, 2 * u - ub), 2 * u - ub, pr)
            Js += dt * Q[[5, 2]]                                  # mended by the reader: means by the trapezium rule on Q itself
        ub, u, pr = u, v, q
        assert abs(u).max() < 10, 'blown up'
        rows.append((i * dt, Q[5], Q[2], flow(u), Js[0], Js[1], Q[0], Q[1]))
        if i % max(1, n // 20) == 0:
            print('t %.4f torque %.4f thrust %.4f flow %.5f' % rows[-1][:4], it, '%.0f s' % (time.time() - t0), flush=True)
o = np.array(rows)
np.savez(sys.argv[1], t=o[:, 0], torque=o[:, 1], thrust=o[:, 2], flow=o[:, 3], side=o[:, 6:], slow=slow, cells=ne, mem=mem(), args=np.array(sorted(a.items())))
print('end', len(rows) - 1, 'mem %.2f GiB' % mem(), '%.0f s' % (time.time() - t0))
