"""spec.py OUT ARM[,ARM...]:N:E[:p1][:nzK] ...: a room n x n x nz cells, its floor E under a lattice plane (a layer of cells of height E; negative: over it, no layer). No body (a ball far away).
Dense: least and top values of the cycle on the exact kernel of the volume rows. p0: the layer and the cells above it have one parent; p1: they have not."""
import sys, json, time, resource, numpy as np, scipy.linalg as sla, scipy.sparse as sp
import fd, bx, lf, mg
from core import gauss

class Room:
    def __init__(s, n, e, par=0, nz=3, r=100., ng=4, side=.2):
        s.r, s.L, s.h0 = r, 0, 1.
        lay = e > 0
        z0 = -(1 if lay else 0) - (1 if (par == 1) == lay else 0)          # p0: index of the first cell over the plane is odd with a layer (parent shared), p1: even
        s.org = np.array([0., 0., float(z0)])
        s.o, s.n = [np.zeros(3, np.int64)], [np.array([n, n, nz - z0], np.int64)]
        s.C = np.array([[n / 2, n / 2, 1e4], [0., 0., 0.]])
        s.R = np.array([1., 0., side, side, -e, n - side, n - side, nz - .3])
        s.lk = np.full(1, 1.); s.sh = [tuple(int(x) for x in 2 * s.n[0] + 3)]; s.sz = np.array([0, 3 * int(np.prod(s.sh[0]))])
        gx, gw = gauss(ng); fx, fw = gauss(4); d = np.array([0., 0., 1.])
        I = np.argwhere(np.ones(tuple(s.n[0]), bool)); nc = len(I)
        o = [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
        fd.asm(I.astype(np.int64), 0, 1., s.org, s.C, s.R, d, s.lk, gx, gw, fx, fw, np.ones((nc, 1, 27)), 0, *o)
        v = o[6] > 0; s.leaf = [(0, tuple(x)) for x in I[v]]; s.nleaf = [int(v.sum())]
        s.piv = o[7][v]; s.nrow = 4 * len(s.leaf); s.one = o[4][v].ravel(); s.one /= np.linalg.norm(s.one); s.ge = s.proj(o[3][v].ravel()); s.e0 = float(o[5][v].sum()); s.tie, s.chain = 'as is', False
    def proj(s, p): return p - s.one * (s.one @ p)

def system(S):
    d = np.array([0., 0., 1.]); return bx.BLeaf(S, d, lf.Leaf(S, d), 'box', 'parts', 'block')

def kernel(D, B):
    """functions with every row zero, orthonormal in the energy; D root (sparse), B rows"""
    sc = 1 / np.sqrt(np.asarray(D.multiply(D).sum(0)).ravel()); R = np.linalg.qr((D @ sp.diags(sc)).toarray(), mode='r')
    A = sla.solve_triangular(R, (B @ sp.diags(sc)).toarray().T, trans='T')
    nr = np.linalg.norm(A, axis=0); Q, T, p = sla.qr(A / np.where(nr > 0, nr, 1), pivoting=True); t = abs(np.diag(T)); rk = int((t > 1e-10 * t[0]).sum())
    return sc[:, None] * sla.solve_triangular(R, Q[:, rk:]), rk, float(t[rk - 1]), float(t[rk]) if rk < len(t) else 0.

def lines(S, W=1):
    """sets of leaves: the layer's lines in x and in y, each with the row above it (W cells wide)"""
    z = np.array([x[2] for _, x in S.leaf]); zl = min(z); X = np.array([x for _, x in S.leaf]); out = []
    for a in (0, 1):
        for i in range(S.n[0][a] - W + 1): out.append(np.flatnonzero((X[:, 2] <= zl + 1) & (X[:, a] >= i) & (X[:, a] < i + W)))
    return out
def slab(S): X = np.array([x for _, x in S.leaf]); return [np.flatnonzero(X[:, 2] <= X[:, 2].min() + 1)]

def cycle_of(S, Lf, arm):
    kw = {}; a = arm.split('+'); X = []
    for q in a[1:]:
        if q[:4] == 'line': X += lines(S, int(q[4:] or 1))
        if q == 'slab': X += slab(S)
    kw['extra'] = X or None
    M = mg.MG(S, Lf, null='drop', home=mg.homes(S) if a[0] == 'big' else None, shift=int(a[0] == 'shift'), **kw)
    if a[0] == 'two': N = mg.MG(S, Lf, null='drop', shift=1); return (lambda r: mg.cycle2(M, N, r)), [M, N]
    return (lambda r: mg.cyclec(M, r)), [M]

def one(case, out):
    q = case.split(':'); t0 = time.time(); n, e = int(q[1]), float(q[2]); kw = {}
    for o in q[3:]:
        if o[0] == 'p': kw['par'] = int(o[1:])
        if o[:2] == 'nz': kw['nz'] = int(o[2:])
    S = Room(n, e, **kw); Lf = system(S); D = Lf.D.tocsr()[:Lf.nk].tocsc(); Z, rk, lo, hi = kernel(D, Lf.B); DZ = D @ Z; KZ = D.T @ DZ; z = np.array([x[2] for _, x in S.leaf])
    for arm in q[0].split(','):
        res = dict(case=case, arm=arm, n=n, e=e, **kw, unknowns=int(Lf.n), leaves=len(S.leaf), ker=int(Z.shape[1]), rank=[rk, lo, hi])
        try:
            cyc, Ms = cycle_of(S, Lf, arm); X = cyc(KZ); A = KZ.T @ X; res['asym'] = float(abs(A - A.T).max()); w, V = np.linalg.eigh((A + A.T) / 2)
            v = DZ @ V[:, 0]; en = (v.reshape(-1, 81)**2).sum(1); dr = np.asarray(Lf.B @ X); res.update(least=float(w[0]), low=[float(x) for x in w[:12]], n1=int((w < .1).sum()), n2=int((w < .01).sum()), top=float(w[-1]), rows=float(abs(dr).max()),
                layer=float(en[z == z.min()].sum() / en.sum()), above=float(en[z == z.min() + 1].sum() / en.sum()), moved=[m.moved for m in Ms], stored=[m.stored() for m in Ms], npatch=[len(l.pl) for l in Ms[0].lev], widest=max(len(p) for p in Ms[0].lev[0].pl), short=[[int(l.M.K), l.badT[:3]] for l in Ms[0].lev if l.badT])
        except Exception as ex:
            import traceback; res['fail'] = traceback.format_exc()[-500:]
        res.update(sec=time.time() - t0, gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20); out.append(res)
        print(arm, 'n', n, 'e', e, kw, {k: res.get(k) for k in ('unknowns', 'least', 'n1', 'n2', 'top', 'asym', 'rows', 'layer', 'above', 'moved', 'fail', 'sec', 'gib')}, flush=True)

if __name__ == '__main__':
    out = []
    for c in sys.argv[2:]: one(c, out); json.dump(out, open(sys.argv[1], 'w'))
