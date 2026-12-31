"""Corner blocks + a coarse grid that also knows the scalar: smooth phi alone, and smooth phi with its own slope taken out of the coat's potential (the near copies). Energy unchanged."""
import sys, json, time, numpy as np, scipy.sparse as sp
from helper import *
def more(s, step):
    ax = []
    for a in s.ax: k = np.unique(np.append(np.arange(0, a.nc + 1, step), a.nc)); ax.append(Axis(a.l[k]))
    def full(a, x):
        c = np.clip(np.searchsorted(a.l, x) - 1, 0, a.nc - 1); e = a.ev(c, x[:, None]); r = np.arange(len(x))[:, None]; o = []
        for q in e: V = np.zeros((len(x), a.n)); V[r, c[:, None] + np.arange(4)] = q[:, 0]; o.append(V)
        return o
    m = s.m; cl = lambda x: np.clip(x, 0, None); PX = [full(ax[k], cl(m.X[:, k])) for k in range(3)]; PE = [full(ax[k], cl(m.emid[:, k])) for k in range(3)]; T = s.T.tocsr()
    t3 = lambda P, o: np.einsum('pi,pj,pk->pijk', P[0][o[0]], P[1][o[1]], P[2][o[2]]).reshape(len(P[0][0]), -1); un = np.eye(3, dtype=int); nc = int(np.prod([a.n for a in ax]))
    def num(o):                                               # numbers of the o-th derivative of each spline
        R = np.zeros((m.nd, nc)); R[:4 * m.nv:4] = t3(PX, o)
        for k in range(3): R[k + 1:4 * m.nv:4] = t3(PX, o + un[k]) if (o + un[k]).max() < 3 else 0
        g = [t3(PE, o + un[k]) if (o + un[k]).max() < 3 else 0 for k in range(3)]; R[4 * m.nv::2] = sum(m.n1[:, [k]] * g[k] for k in range(3)); R[4 * m.nv + 1::2] = sum(m.n2[:, [k]] * g[k] for k in range(3)); return R
    pad = lambda R, c: sp.kron(sp.csr_matrix(np.where(np.abs(R) < 1e-12, 0, R)), sp.csr_matrix(np.eye(4)[:, [c]]), 'csr'); ph = pad(num(0 * un[0]), 3); gr = sum(pad(num(un[k]), k) for k in range(3))
    P = sp.kron(sp.kron(ax[0].red('zero' if s.way == 'z' else 'even', 'free'), ax[1].red('zero', 'free')), ax[2].red('free', 'free'), 'csr'); N = sp.diags(1 / np.asarray(T.multiply(T).sum(0)).ravel()); z = sp.csr_matrix((s.nR, nc)); f = lambda C: N @ T.T @ sp.vstack([C, z]) @ P
    C = sp.hstack([f(ph), f(ph - gr)], 'csc'); k = np.asarray(abs(C).sum(0)).ravel() > 1e-12; return C[:, np.where(k)[0]].tocsr()
if __name__ == '__main__':
    for a in sys.argv[1:]:
        k = json.loads(a); s = scene(**k); A, b = s.A, s.b; F, i = force(s, extra=True); xs = s.x; print(f'HELP {json.dumps(k)} F {F:.5f} cond {i["cond"]:.1e} unknowns {len(b)}', flush=True); t0 = time.time()
        say = lambda t, M: print(f'HELP   {t:62s} coarse {getattr(M, "nc", 0)}  {cg(A, b, M, xs, 1500)}  time {time.time() - t0:.0f}', flush=True)
        L, _ = patches(s); C2, C1 = coarse(s, 2), coarse(s, 1); M2, M1 = more(s, 2), more(s, 1)
        say('corner blocks + every line', Sweep(A, L, C1)); say('  + scalar on every second line', Sweep(A, L, sp.hstack([C1, M2], 'csr'))); say('  + scalar on every line', Sweep(A, L, sp.hstack([C1, M1], 'csr'))); say('  every second line, scalar on every line', Sweep(A, L, sp.hstack([C2, M1], 'csr')))
