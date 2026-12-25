"""Reference without a lattice: the same disc mesh and closing-gap law, a thin film between the face and the wall with both velocity parts of the face (pressure flow and drag flow, both faces no-slip), film taken at mid-step.
python lub3.py OUT.json key=value"""
import numpy as np, scipy.sparse as sp, json, sys, time
import law as La, ref as Re, one
from lub import solve_
DEF = dict(one.DEF, Hb=.05, reachx=.7, film=1)
def side_load(X, m, R):
    """horizontal load without a moment about the lowest point: m (1 - c (y - R)), sum 1"""
    y = X[:, 1] - X[:, 1].min(); c = (m @ y) / (m @ (y * (y - R))); f = m * (1 - c * (y - R)); return f / f.sum()
def stats_(*a):
    """contact numbers; not a number while the pressure has no peak near the middle yet (reading only)"""
    try: return La.stats(*a)
    except TypeError: return {k: float('nan') for k in ('load', 'beff', 'bhalf', 'peak', 'gc', 'xc')}
def run(o, log=False):
    b, P, pm, dep, s, p0 = Re.params(o); Hc = min(o['Hs'] * s, o['Hbmax'] * b); R = o['R']; X, T, loop, E = La.graded_disc(R, Hc, o['half'] * b, o['grow'], o['Hmax'] * R); B = one.Ca.Body(X, T, [loop], np.zeros(T.shape), o['G'], 2 * o['G'] * o['nu'] / (1 - 2 * o['nu']), 1., None, 0.); n = len(X); L = La.Law(X, E, [(np.zeros(2), np.array([0., 1.]))], p0, s, 6, o['law']); mu = o['mu']; ts = 4 * mu * b ** 3 / (P * (2.4 * s) ** 2); x = X + [0, o['g0d'] * dep]; m = np.bincount(B.T.ravel(), np.repeat(B.A0 / 3, 3), n); m /= m.sum(); fs = side_load(X, m, R)
    e = E[(np.abs(X[E]).max(1)[:, 0] < o['reachx'] * R) & (X[E][:, :, 1].max(1) < R)]; e = np.where((x[e[:, 1], 0] > x[e[:, 0], 0])[:, None], e, e[:, ::-1]); u, k = np.unique(e, return_counts=True); fn = u[k == 2]; num = np.full(n, -1); num[fn] = np.arange(len(fn)); i = num[e]; z, w = np.polynomial.legendre.leggauss(6); z = .5 * (z + 1); w = .5 * w; ph = np.stack([1 - z, z]); t = 0.; dt = o['dt0'] * ts; out = []; t0 = time.time(); p = np.zeros(len(fn)); done = 0; ang = 0.; Ee = B.energy(B.F(x)) + L.energy(x); vp = 0 * x; stop = 'end'
    def mats(xm):
        a, c = xm[e[:, 0]], xm[e[:, 1]]; dx, dy = (c - a).T; h = a[:, 1][:, None] * (1 - z) + c[:, 1][:, None] * z; sg = np.array([-1., 1.]); I = [[], [], [], [], [], [], [], [], []]
        for q in (0, 1):
            ok = i[:, q] >= 0
            for r in (0, 1):
                pp = (ph[q] * ph[r]) @ w; mx = -pp * dy - sg[q] * ((h * ph[r]) @ w) / 2; I[0].append(i[ok, q]); I[1].append(e[ok, r]); I[2].append((mx)[ok]); I[0].append(i[ok, q]); I[1].append(n + e[ok, r]); I[2].append((pp * dx)[ok])
                k2 = ok & (i[:, r] >= 0); I[3].append(i[k2, q]); I[4].append(i[k2, r]); I[5].append((sg[q] * sg[r] * ((h ** 3) @ w) / (12 * mu * dx))[k2]); I[6].append(e[:, q]); I[7].append(e[:, r]); I[8].append(mu * dx * ((ph[q] * ph[r] / h) @ w))
        j = [np.concatenate(v) for v in I]; return sp.csr_matrix((j[2], (j[0], j[1])), (len(fn), 2 * n)), sp.csr_matrix((j[5], (j[3], j[4])), (len(fn),) * 2), sp.csr_matrix((j[8], (j[6], j[7])), (2 * n, 2 * n))
    for step in range(int(o['steps'])):
        if step:
            ev = o['release'] or (o['sidet'] if o['side'] else 0.); nt = ev if ev > t / ts + 1e-12 else 0.; dt = min(dt * o['grow_t'], (o['dtev'] if done else o['dtmax']) * ts)
            if ev and not done and t / ts >= ev - 1e-12: dt = o['dt0'] * ts; done = 1
            elif nt and t + dt > nt * ts * (1 - 1e-9): dt = nt * ts - t
        t += dt; on = 1. if not o['release'] or t <= o['release'] * ts * (1 + 1e-12) else -o['pull']; f = np.r_[(o['side'] * P if t > o['sidet'] * ts * (1 + 1e-12) else 0.) * fs, -P * on * m]; xo = x.copy(); d0 = vp * dt; d0 = d0 * L.reach(x, d0); xg = xo + .5 * d0; ok = False; AA = []
        for pas in range(25):
            M, K, S = mats(xg); xs = x.copy()
            for it in range(60):
                ge, R_ = Re.elastic(B, x); gl, Rl = L.deriv(x); H = (R_.T @ R_).tocsr() + S / dt + (0 if Rl is None else Rl.T @ Rl) + sp.eye(2 * n) * 1e-13; dq = (x - xo).T.ravel(); r1 = f - ge - gl - S @ dq / dt + M.T @ p; r2 = -(M @ dq) - dt * (K @ p); d = solve_(sp.bmat([[H, M.T], [M, -dt * K]], format='csr'), np.r_[r1, r2]); q = d[:2 * n].reshape(2, -1).T; st = L.reach(x, q); x = x + st * q; p = p - st * d[2 * n:]; sz = np.abs(q).max() / s
                if st == 1 and sz < (1e-3 if pas == 0 else 1e-7): break
            sz = np.abs(x - xs).max() / s
            if pas and sz < 1e-6: ok = True; break
            r_ = (.5 * (xo + x) - xg).ravel(); AA = (AA + [(xg.ravel(), r_)])[-5:]; v_ = xg.ravel() + r_
            if len(AA) > 1: dF = np.stack([AA[j + 1][1] - AA[j][1] for j in range(len(AA) - 1)], 1); c_ = np.linalg.lstsq(dF, r_, rcond=1e-10)[0]; v_ = v_ - sum(c_[j] * (AA[j + 1][0] - AA[j][0] + AA[j + 1][1] - AA[j][1]) for j in range(len(c_)))
            w_ = v_.reshape(-1, 2) - xo; xg = xo + min(1., L.reach(xo, w_)) * w_
        if not ok and sz > 1e-3: stop = 'passes %d %.1e' % (step, sz)
        g = L.gaps(x)[0]; sh = float(L.w @ (p0 * La.pressure(g / s))) / P; r = stats_(X, x, L, P, b, pm); En = B.energy(B.F(x)) + L.energy(x); c0, c1 = m @ xo, m @ x; zx, zy = xo - c0, x - c1; ang += float(np.arctan2(m @ (zx[:, 0] * zy[:, 1] - zx[:, 1] * zy[:, 0]), m @ (zx * zy).sum(1))); ff = M.T @ p - S @ (x - xo).T.ravel() / dt; r.update(t=t / ts, dt=dt / ts, share=sh, film=float(ff[n:].sum()) / P, fric=float(ff[:n].sum()) / P, xw=float(c1[0]) / b, yw=float(c1[1] - R) / dep, ang=ang, gmin=float(g.min()) / s, pas=pas, sz=float(sz)); out.append(r); vp = (x - xo) / dt
        if log: print({k_: float('%.4g' % v) for k_, v in r.items()}, flush=True)
        if t > o['tend'] * ts * (1 - 1e-9) or (done and r['gmin'] > o['gopen']) or time.time() - t0 > o['budget']: break
    Tm = np.array([q['t'] for q in out]); Yy = np.array([q['share'] for q in out]); tt = {str(a): next((float(Tm[j - 1] + (Tm[j] - Tm[j - 1]) * (a - Yy[j - 1]) / (Yy[j] - Yy[j - 1])) for j in range(1, len(Tm)) if Yy[j] >= a > Yy[j - 1]), None) for a in (.5, .9, .99)}
    return dict(stop=stop, times=tt, steps=len(out), info=dict(b=b, P=P, s=s, tstar=ts, depth=dep, nodes=n, faces=len(E)), end=out[-1], hist=out, opt=o, secs=time.time() - t0)
if __name__ == '__main__': o = Re.args(sys.argv[2:], DEF); r = run(o, bool(o['log'])); json.dump(r, open(sys.argv[1], 'w'), default=float); print(r['stop'], r['times'], r['steps'], r['secs'])
