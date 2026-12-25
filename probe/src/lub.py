"""Time reference without lattice: the disc's mesh, the closing-gap law, and a thin-film (Reynolds, both faces no-slip) pressure between the faces and the wall.  python lub.py OUT.json key=value"""
import numpy as np, scipy.sparse as sp, json, sys, time
import law as La, ref as Re
DEF = dict(Re.DEF, g0d=1., mu=1., dt0=.005, grow_t=1.07, tend=8., reach=.7, R=6., fric=0.)
def run(o, log=False):
    b, P, pm, dep, s, p0 = Re.params(o); B, E = Re.body(o); X = B.X; n = len(X); L = La.Law(X, E, [(np.zeros(2), np.array([0., 1.]))], p0, s, 6, o['mode']); ts = 4 * o['mu'] * b ** 3 / (P * (2.4 * s) ** 2); x = X + [0, o['g0d'] * dep]; m = np.bincount(B.T.ravel(), np.repeat(B.A0 / 3, 3), n); f = np.r_[0 * m, -P * m / m.sum()]; tie = 1e-3 * o['G'] * np.r_[m, 0 * m] / m.sum(); X0 = X.T.ravel()
    e = E[(np.abs(X[E]).max(1)[:, 0] < o['reach'] * o['R']) & (X[E][:, :, 1].max(1) < o['R'])]; e = np.where((x[e[:, 1], 0] > x[e[:, 0], 0])[:, None], e, e[:, ::-1]); u, k = np.unique(e, return_counts=True); fn = u[k == 2]; num = np.full(n, -1); num[fn] = np.arange(len(fn)); t = dt = o['dt0'] * ts; S = Re.Solver(shift=0.); out = []; t0 = time.time(); p = np.zeros(len(fn)); z, w = np.polynomial.legendre.leggauss(4); z = .5 * (z + 1); w = .5 * w
    while True:
        xo = x.copy()
        for it in range(60):
            dx = x[e[:, 1], 0] - x[e[:, 0], 0]; hq = xo[e[:, 0], 1][:, None] * (1 - z) + xo[e[:, 1], 1][:, None] * z if it == 0 else x[e[:, 0], 1][:, None] * (1 - z) + x[e[:, 1], 1][:, None] * z
            if it < 6: hm = (hq ** 3) @ w / (12 * o['mu'])                 # the film's conductance follows the solve for its first passes, then stays: converged to the same answer to the last digits kept
            i = num[e]; K = sp.csr_matrix(((hm / dx)[:, None].repeat(4, 1).ravel() * np.tile([1, -1, -1, 1.], len(e)), (i[:, [0, 0, 1, 1]].ravel(), i[:, [0, 1, 0, 1]].ravel())), shape=(len(fn) + 1,) * 2) if False else None
            ok = lambda a, c: (i[:, a] >= 0) & (i[:, c] >= 0); K = sum(sp.csr_matrix((v[ok(a, c)], (i[ok(a, c), a], i[ok(a, c), c])), (len(fn), len(fn))) for a, c, v in ((0, 0, hm / dx), (1, 1, hm / dx), (0, 1, -hm / dx), (1, 0, -hm / dx))); M = sum(sp.csr_matrix((v[i[:, a] >= 0], (i[i[:, a] >= 0, a], n + e[i[:, a] >= 0, c])), (len(fn), 2 * n)) for a, c, v in ((0, 0, dx / 3), (1, 1, dx / 3), (0, 1, dx / 6), (1, 0, dx / 6)))
            ge, R_ = Re.elastic(B, x); gl, Rl = L.deriv(x); H = (R_.T @ R_).tocsr() + sp.diags(tie) + (0 if Rl is None else Rl.T @ Rl); r1 = f - ge - gl - tie * (x.T.ravel() - X0) + M.T @ p; r2 = -(M @ (x - xo).T.ravel()) - dt * (K @ p)
            A = sp.bmat([[H, M.T], [M, -dt * K]], format='csr'); d = S(A, np.r_[r1, r2]) if False else solve_(A, np.r_[r1, r2]); q = d[:2 * n].reshape(2, -1).T; dp = -d[2 * n:]; st = L.reach(x, q); x = x + st * q; p = p + st * dp
            if it > 6 and st == 1 and np.abs(q).max() < 1e-7 * s: break
        g = L.gaps(x)[0]; sh = float(L.w @ (p0 * La.pressure(g / s))) / P; r = La.stats(X, x, L, P, b, pm); r.update(t=t / ts, share=sh, its=it + 1); out.append(r)
        if log: print({k: float('%.4g' % v) for k, v in r.items()}, flush=True)
        if t > o['tend'] * ts: break
        dt *= o['grow_t']; t += dt
    T = np.array([q['t'] for q in out]); Y = np.array([q['share'] for q in out]); tt = {str(a): float(np.interp(a, Y, T)) if Y.max() > a else None for a in (.5, .9, .99)}; return dict(times=tt, tstar=ts, hist=out, nodes=n, steps=len(out), secs=time.time() - t0)
def solve_(A, r):
    from solve import Fac
    d = 1 / np.sqrt(np.abs(A.diagonal())); D = sp.diags(d); K = (D @ A @ D).tocsr(); F = Fac(K, -2); y = F((d * r)[:, None])[:, 0]; e = d * r - K @ y; y = y + F(e[:, None])[:, 0]; F.free(); return d * y
if __name__ == '__main__': o = Re.args(sys.argv[2:], DEF); r = run(o, True); r['opt'] = o; json.dump(r, open(sys.argv[1], 'w'), default=float); print(r['times'], r['tstar'], r['steps'], r['secs'])
