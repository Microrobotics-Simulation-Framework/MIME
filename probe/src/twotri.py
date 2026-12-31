"""twotri.py MODE NAME1+NAME2 GAPS LEVELS: slow flow between two SHARP bodies, each with its own grid of split triangles; no function left out (weak law, EPS).
Every piece is a common piece of the grids that are alive there; a piece is halved until no wider than THETA x (DA + DB). MODE ours | judge."""
import os, sys, json, time; os.environ['TAU'] = '0'
import numpy as np
import rule; from rule import *
from weakrest import ownmat, solve as weaksolve
TH = float(os.environ.get('THETA', .5)); EPS = os.environ.get('EPS', '1e-6'); M0, M1 = .34, .46
def cutpairs(A, B):
    """common parts of triangles A and B (counter-clockwise), given as pairs: triangles"""
    P = np.zeros((len(A), 6, 2)); P[:, :3] = A; P[:, 3:] = A[:, 2:3]; n = np.full(len(A), 3)
    for k in range(3):
        p, q = B[:, k], B[:, (k + 1) % 3]; e = q - p; w = P.shape[1]; g = e[:, None, 0] * (P[..., 1] - p[:, None, 1]) - e[:, None, 1] * (P[..., 0] - p[:, None, 0]); i = np.arange(w); nx = np.where(i + 1 < n[:, None], i + 1, 0); r = np.arange(len(P))[:, None]; g1, Q = g[r, nx], P[r, nx]; live = i < n[:, None]
        with np.errstate(all='ignore'): X = P + (Q - P) * (g / (g - g1))[..., None]
        ok = np.stack([(g >= 0) & live, (g * g1 < 0) & live], 2).reshape(len(P), -1); V = np.stack([P, X], 2).reshape(len(P), -1, 2); o = np.argsort(~ok, 1, kind='stable'); c = ok.sum(1); m = max(int(c.max(initial=3)), 3); W = V[r, o[:, :m]]; W = np.where((np.arange(m) < c[:, None])[..., None], W, W[np.arange(len(P)), np.maximum(c - 1, 0)][:, None]); h = c > 2; P, n, B = np.nan_to_num(W[h]), c[h], B[h]
    T = np.concatenate([np.stack([P[n > k + 1, 0], P[n > k + 1, k], P[n > k + 1, k + 1]], 1) for k in range(1, P.shape[1] - 1)]); e, f = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; return T[abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) > 1e-18]
class Two(Pair):
    def __init__(s, A, B, lev, slope=True, step='cubic'):
        s.A, s.B, s.R = A, B, Room(lev); s.slope = slope; s.step = step; s.lev = lev; s.off = (0, A.n, A.n + B.n); s.n = A.n + B.n + s.R.n; s.K = [0, 0]; s.npts = 0; s.area = 0; d = lambda b, X: np.nan_to_num(b.dist(*T.xy(X)).c[0])
        small = [np.concatenate([np.stack([b.V[b.E][:, k], b.V[b.E][:, (k + 1) % 3], b.cen], 1) for k in range(3)]) + b.c for b in (A, B)]
        lo, hi = [t.min(1) for t in small], [t.max(1) for t in small]; I, J = [], []
        for c in range(0, len(lo[0]), 1000): h = (lo[0][c:c + 1000, None] <= hi[1][None]).all(2) & (hi[0][c:c + 1000, None] >= lo[1][None]).all(2); i, j = np.nonzero(h); I.append(i + c); J.append(j)
        I, J = np.concatenate(I), np.concatenate(J); both = cutpairs(small[0][I], small[1][J]) if len(I) else np.zeros((0, 3, 2)); s.common = len(both); both = s.halve(both, d)
        x, w = np.polynomial.legendre.leggauss(NG); x = (x + 1) / 2; w = w / 2; a, b = np.meshgrid(x, x, indexing='ij'); g = np.stack([(1 - a).ravel(), (a * (1 - b)).ravel(), (a * b).ravel()], 1); gw = (w[:, None] * w * a).ravel(); s.pieces = len(both)
        for kind, F in ((0, both), (1, small[0]), (2, small[1])):
            for c in range(0, len(F), 1500): f = F[c:c + 1500]; Jc = np.abs(np.linalg.det(f[:, 1:] - f[:, :1])); s.put(np.einsum('qi,tid->tqd', g, f).reshape(-1, 2), np.outer(Jc, gw).ravel(), kind)
        X, w = s.R.points(5)
        for c in range(0, len(X), 20000): s.put(X[c:c + 20000], w[c:c + 20000], 3)
    def halve(s, F, d):
        done = []
        for _ in range(30):
            if not len(F): break
            g = np.stack([d(s.A, F[:, k]) + d(s.B, F[:, k]) for k in range(3)] + [d(s.A, F.mean(1)) + d(s.B, F.mean(1))]).min(0); L = np.stack([np.hypot(*(F[:, (k + 1) % 3] - F[:, k]).T) for k in range(3)], 1); bad = L.max(1) > TH * g; done.append(F[~bad]); F, k = F[bad], L[bad].argmax(1); r = np.arange(len(F)); p, q, o = F[r, k], F[r, (k + 1) % 3], F[r, (k + 2) % 3]; m = (p + q) / 2; F = np.concatenate([np.stack([p, m, o], 1), np.stack([m, q, o], 1)])
        return np.concatenate(done) if done else F
    def put(s, X, w, kind):
        A, B = s.A, s.B; o = (X[:, 0] > ROOM[0]) & (X[:, 0] < ROOM[1]) & (X[:, 1] > ROOM[2]) & (X[:, 1] < ROOM[3])
        if kind: o &= ~(A.inside(X) | B.inside(X))
        X, w = X[o], w[o]
        if not len(w): return
        DA, DB, I, V = s.rows(X); gA, gB = [1 - H5((D - M0) * (1 / (M1 - M0))).c[0] for D in (DA, DB)]; w = w * [gA * gB, gA * (1 - gB), gB * (1 - gA), (1 - gA) * (1 - gB)][kind]; k = w > 0; I, V, w = I[k], V[:, k], w[k]; s.npts += len(w); s.area += w.sum()
        if not len(w): return
        r, c = np.nonzero(I >= 0); N = s.n + 8; col = I[r, c]; E = lambda q: sp.csr_matrix((q[r, c], (r, col)), shape=(len(w), N)); W = sp.diags(w)
        for m, qs in ((0, (V[3] - V[5], 2 * V[4])), (1, (V[1], V[2]))):
            for q in qs: e = E(q); s.K[m] = s.K[m] + e.T @ (W @ e)
def bodies(name, gap, dx, lev):
    from polys import outline
    a, b = name.split('+'); f = np.array([1, -1.]); up = lambda g: (lambda P, c: ((P * f + [0, 2])[::-1], c * f + [0, 2]))(*outline(a, g, 0.)); return Tri(*up(0.), up(0.), lev), Tri(*outline(b, gap, dx), outline(b, 1., 0.), lev)
def inside(P):
    def go(X): e = np.roll(P, -1, 0) - P; return np.all([e[i, 0] * (X[:, 1] - P[i, 1]) - e[i, 1] * (X[:, 0] - P[i, 0]) > 0 for i in range(len(P))], 0)
    return go
if __name__ == '__main__':
    mode, name = sys.argv[1:3]; G = [float(v) for v in sys.argv[3].split(',')]; T0 = time.time(); nm = dict(slide=3, approach=4, turn=5); S = (0., 1280.); dx = float(os.environ.get('DX', 0))
    for g in G:
        for lev in sys.argv[4].split(','):
            if mode == 'judge':
                import fit2; o, i = fit2.solve(name, g, dx, S, float(lev)); [print(json.dumps(dict(who='judge', name=name, gap=g, m=float(lev), a=a, R=np.round(np.diag(o[a]), 6).tolist(), n=i['n'], leak=float('%.1e' % i['leak']), t=round(time.time() - T0))), flush=True) for a in S]; continue
            for sl_ in ((True, False) if os.environ.get('BOTH', '1') == '1' else (True,)):
                A, B = bodies(name, g, dx, int(lev)); A.inside, B.inside = inside(A.P), inside(B.P); p = Two(A, B, int(lev), slope=sl_); O = ownmat(p)
                for a in S: o = weaksolve(p, a, EPS, O, cond=True); print(json.dumps(dict(who='ours', name=name, gap=g, lev=int(lev), slope=sl_, theta=TH, ng=NG, eps=EPS, a=a, R=np.round(o['R'], 6).tolist(), n=o['n'], cond=float('%.1e' % o['cond']), common=p.common, pieces=p.pieces, pts=p.npts, area=round(p.area, 9), C=np.round(o['own'] / o['R'], 1).tolist(), t=round(time.time() - T0))), flush=True)
