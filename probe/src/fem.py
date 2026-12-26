"""Second own reference: fitted mesh.  Half disc, nine-node quads in polar cells graded to the lowest point, finite strain, energy G/2 (|F|^2 - 2 - 2 ln J) + lam (J - 1 - ln J); thin film weakly on the moving face (pressure linear an edge), with its shear; closing-gap law per rest length.
Backward Euler, one Newton loop over places and pressure.   python fem.py OUT.json key=value"""
import numpy as np, scipy.sparse as sp, json, sys, time
from scipy.sparse.linalg import splu
import ref
from ref import par, cross
D = dict(ref.D, nt=34, dt=.02, fine=.09)
g3, w3 = np.polynomial.legendre.leggauss(3); g5, w5 = np.polynomial.legendre.leggauss(6)
def q2(t): return np.stack([.5 * t * (t - 1), 1 - t * t, .5 * t * (t + 1)], -1), np.stack([t - .5, -2 * t, t + .5], -1)
def grade(L, h0, flat, r, hmax):
    x = [0.]; h = h0
    while x[-1] < L:
        h = h0 if x[-1] < flat else min(h * r, hmax); x.append(x[-1] + h)
    return np.array(x) * L / x[-1]
class Mesh:
    def __init__(m, o):
        R, a = o['R'], o['bR']; f = o['fine']; r = 1 + 2.6 * f; th = grade(np.pi, f * a, 1.5 * a, r, .3); de = grade(1., f * a, .5 * a, r, .25)          # angle from the bottom, depth / R
        mid = lambda z: np.sort(np.r_[z, .5 * (z[1:] + z[:-1])]); T, Z = mid(th), mid(de); nt, nz = len(T), len(Z); I = np.arange(nt * nz).reshape(nz, nt); I[-1] = I[-1, 0]; u, I = np.unique(I, return_inverse=True); I = I.reshape(nz, nt); r_ = R * (1 - Z); X = np.zeros((len(u), 2)); X[I] = np.stack([r_[:, None] * np.sin(T), R - r_[:, None] * np.cos(T)], -1)
        m.X = X; m.E = np.array([[I[2 * i + a_, 2 * j + b_] for a_ in range(3) for b_ in range(3)] for i in range(len(de) - 1) for j in range(len(th) - 1)]); N1, d1 = q2(g3); N, dN = [], []
        for i in range(3):
            for j in range(3): N.append(np.outer(N1[i], N1[j]).ravel()); dN.append(np.stack([np.outer(d1[i], N1[j]).ravel(), np.outer(N1[i], d1[j]).ravel()], -1))
        N, dN = np.array(N), np.array(dN); W = np.outer(w3, w3).ravel(); J = np.einsum('qad,ead->eqd' if 0 else 'qak,ead->eqdk', dN, X[m.E]); det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]; iJ = np.linalg.inv(J); m.B = np.einsum('qak,eqkd->eqad', dN, iJ); m.w = abs(det) * W; m.mass = np.bincount(m.E.ravel(), np.einsum('eq,qa->ea', m.w, N).ravel(), len(X)); m.n = len(X); m.F = I[0]; m.sym = np.unique(np.r_[I[:, 0], I[:, -1]]); m.T = T; dof = (2 * m.E[:, :, None] + [0, 1]).reshape(len(m.E), 18); m.r, m.c = np.repeat(dof, 18, 1).ravel(), np.tile(dof, (1, 18)).ravel(); m.dof = dof
    def solid(m, x, G, lam):
        F = np.einsum('ead,eqak->eqdk', x[m.E], m.B); J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
        if J.min() <= 0: return None, None, np.inf
        C = np.stack([np.stack([F[..., 1, 1], -F[..., 1, 0]], -1), np.stack([-F[..., 0, 1], F[..., 0, 0]], -1)], -2); H = C / J[..., None, None]          # inverse transposed
        P = G * (F - H) + (lam * (J - 1))[..., None, None] * H; f = np.einsum('eq,eqdk,eqak->ead', m.w, P, m.B); b = np.einsum('eqdk,eqak->eqad', H, m.B); BB = np.einsum('eq,eqak,eqbk->eab', m.w * G, m.B, m.B); K = np.zeros((len(m.E), 9, 2, 9, 2)); K[:, :, 0, :, 0] = BB; K[:, :, 1, :, 1] = BB
        c1 = m.w * lam * J; c2 = m.w * (G - lam * (J - 1)); K += np.einsum('eq,eqad,eqbg->eadbg', c1, b, b) + np.einsum('eq,eqag,eqbd->eadbg', c2, b, b); return np.bincount(m.dof.ravel(), f.ravel(), 2 * m.n), K.ravel(), J.min()
def solve(o, dtf):
    b, P, dep, s, p0, ts = par(o); p0 *= o['law'] or 1e-30; R, mu = o['R'], o['mu']; m = Mesh(o); G = o['G']; lam = 2 * G * o['nu'] / (1 - 2 * o['nu']); n = m.n; ne = int(np.searchsorted(m.T[::2], np.arcsin(o['reach']))) ; ed = np.stack([m.F[2 * np.arange(ne) + k] for k in range(3)], 1); pn = 2 * n + np.stack([np.arange(ne), np.arange(ne) + 1], 1); ntot = 2 * n + ne + 1
    S, dS = q2(g5); L, dL = np.stack([(1 - g5) / 2, (1 + g5) / 2], 1), np.array([-.5, .5]); J0 = np.hypot(*np.einsum('qa,ead->deq', dS, m.X[ed])) * w5; x = m.X + [0, o['g0d'] * dep]; p = np.zeros(ne + 1); t = 0.; out = []; fb = np.zeros(2 * n); fb[1::2] = -m.mass / m.mass.sum(); fix = np.r_[2 * m.sym, ntot - 1]; keep = np.ones(ntot, bool); keep[fix] = 0; kp = np.flatnonzero(keep); dx_, dy_, dp_ = 2 * ed, 2 * ed + 1, pn
    # surface terms: rows (18 blocks)
    while 1:
        rel = o['release'] * ts
        if rel and t >= rel * (1 - 1e-12): Lo = -o['pull'] * P; dt = dtf * ts * .2 * min(1., ((t - rel) / ts + .01) / .15)
        else:
            Lo = P; dt = dtf * ts * min(1., (t / ts + .02) / .4)
            if rel and t + 1.3 * dt > rel: dt = rel - t
        X0 = x; h0 = np.einsum('qa,ea->eq', S, X0[ed][..., 1]); a0 = np.einsum('qa,ea->eq', dS, X0[ed][..., 0]); xq0 = np.einsum('qa,ea->eq', S, X0[ed][..., 0]); x = x.copy()
        for it in range(200):
            f, K, jm = m.solid(x, G, lam); e_ = x[ed]; h = np.einsum('qa,ea->eq', S, e_[..., 1]); hx = np.einsum('qa,ea->eq', dS, e_[..., 1]); a = np.einsum('qa,ea->eq', dS, e_[..., 0]); u = (np.einsum('qa,ea->eq', S, e_[..., 0]) - xq0) / dt; pe = p[pn - 2 * n]; pq = pe @ L.T; px = np.repeat((pe @ dL)[:, None], len(g5), 1); z = np.minimum(h / s, 700.); q = p0 / np.expm1(z); dq = -(q + q * q / p0) / s; c = 1 / (12 * mu)
            M_ = lambda A, wt, B: np.einsum('eq,qa,qb->eab', wt * w5, A, B); V_ = lambda A, wt: np.einsum('eq,qa->ea', wt * w5, A); DL = np.tile(dL, (len(g5), 1))
            # forces on the face (residual = inner force - outer force): pressure (-hx, a) p, shear -(mu u a / h + h px / 2)
            rx = V_(S, hx * pq + mu * u * a / h + h * px / 2); ry = -V_(S, a * pq) - V_(S, q * J0 / w5); Qr = -c * h ** 3 * px / a - h * u / 2; rp = V_(L, (h * a - h0 * a0) / dt) - V_(DL, Qr)
            r = np.zeros(ntot); r[:2 * n] = f - Lo / 2 * -fb * -1 if 0 else f - Lo / 2 * fb; np.add.at(r, dx_, rx); np.add.at(r, dy_, ry); np.add.at(r, dp_, rp)
            bl = [(dx_, dy_, M_(S, pq, dS) + M_(S, -mu * u * a / h ** 2 + px / 2, S)), (dx_, dx_, M_(S, mu * a / h / dt, S) + M_(S, mu * u / h, dS)), (dx_, dp_, M_(S, hx, L) + M_(S, h / 2, DL)), (dy_, dx_, -M_(S, pq, dS)), (dy_, dp_, -M_(S, a, L)), (dy_, dy_, -M_(S, dq * J0 / w5, S)), (dp_, dy_, M_(L, a / dt, S) + M_(DL, 3 * c * h * h * px / a + u / 2, S)), (dp_, dx_, M_(L, h / dt, dS) - M_(DL, c * h ** 3 * px / a ** 2, dS) + M_(DL, h / 2 / dt, S)), (dp_, dp_, M_(DL, c * h ** 3 / a, DL))]
            rr = [m.r] + [np.repeat(A, B.shape[1], 1).ravel() for A, B, _ in bl]; cc = [m.c] + [np.tile(B, (1, A.shape[1])).ravel() for A, B, _ in bl]; vv = [K] + [v.ravel() for *_, v in bl]; A = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), (ntot, ntot))[kp][:, kp]
            sr = np.r_[np.full(2 * n, 1 / (G * s)), np.full(ne + 1, dt / (s * b))][kp]; sc = np.r_[np.full(2 * n, s), np.full(ne + 1, P / b)][kp]; Am = (sp.diags(sr) @ A @ sp.diags(sc)).tocsc(); d = np.zeros(ntot); d[kp] = -sc * splu(Am).solve(sr * r[kp]); dX = d[:2 * n].reshape(-1, 2); dh = np.einsum('qa,ea->eq', S, dX[ed][..., 1]); ng = dh < 0; st = min(1., .7 * float((h[ng] / -dh[ng]).min()) if ng.any() else 1., 3 * s / max(abs(dh[h < 8 * s]).max() if (h < 8 * s).any() else 0, 1e-300))
            while m.solid(x + st * dX, G, lam)[2] < .1: st /= 2
            x = x + st * dX; p = p + st * d[2 * n:]
            if st == 1 and abs(dh).max() < 1e-5 * s: break
        else: raise RuntimeError('not settled')
        t += dt; h = np.einsum('qa,ea->eq', S, x[ed][..., 1]); q = p0 / np.expm1(np.minimum(h / s, 700.)); a = np.einsum('qa,ea->eq', dS, x[ed][..., 0]); xq = np.einsum('qa,ea->eq', S, x[ed][..., 0]); Fc = 2 * float((q * J0).sum()); Ff = 2 * float((a * w5 * (p[pn - 2 * n] @ L.T)).sum()); out.append([t / ts, Fc / P, Ff / P, h.min() / s, x[ed[0, 0], 1] / s, 0., 2 * np.sqrt(2 * float((q * J0 * xq ** 2).sum()) / max(Fc, 1e-300)) / b, it + 1])
        if (rel and t > rel * (1 + 1e-9) and h.min() / s > o['gopen'] * 1.05) or (not rel and t >= o['tend'] * ts): break
    return np.array(out), (n, ne)
def times(o, d):
    r, S = solve(o, d); T = r[:, 0]
    if o['release']: i = T > o['release'] * (1 - 1e-9); return [cross(T[i], r[i, 3], z) - o['release'] for z in (3, 6, 10)] + [r[~i, 1][-1]], r, S
    return [cross(T, r[:, 1], a) for a in (.25, .5, .75, .9)] + [r[-1, 1], r[-1, 3]], r, S
if __name__ == '__main__':
    o = dict(D)
    for q in sys.argv[2:]: k, v = q.split('='); o[k] = type(o[k])(float(v))
    t0 = time.time(); R = dict(opt=o, raw={}); d = o['dt']
    for nm, k in (('a', dict(dt=d)), ('b', dict(dt=d / 2)), ('g', dict(dt=d, fine=o['fine'] * 1.5))):
        oo = dict(o, **k); R['raw'][nm], r, S = times(oo, oo['dt']); print(nm, S, len(r), 'newton %.1f' % r[:, 7].mean(), ['%.5g' % (v or np.nan) for v in R['raw'][nm]], '%.0fs' % (time.time() - t0), flush=True)
        if nm == 'b': R['hist'] = r[:: max(1, len(r) // 400)].tolist()
    A = R['raw']; R['val'] = [None if None in v else 2 * v[1] - v[0] for v in zip(A['a'], A['b'], A['g'])]; R['err'] = [None if None in v else .25 * abs(v[1] - v[0]) + abs(v[2] - v[0]) / 4 for v in zip(A['a'], A['b'], A['g'])]; json.dump(R, open(sys.argv[1], 'w')); print('val', R['val'], 'err', R['err'])
