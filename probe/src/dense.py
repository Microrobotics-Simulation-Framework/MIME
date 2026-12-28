"""Plane flow = curl of (lifts + a constant a body + wall factor x lattice splines of degree p), with mass: least a/2 int |u - w|^2 + int D:D. Work matrices, points, marches."""
import json, math, os, sys, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
import iface, slim, zl, lay
from jets import xy, D6
from slim import shapes, spl5, lifts, names
OPT = dict(p=2, fac='room', nq=8, small=.1, reach=2., seg=192, ratio=4., least=1 / 16, set='Lay', wk=2., wc=1., top=.5, ridge=1e-13)
def ring(c, r, n):
    """circle as a polygon round it"""
    t = 2 * np.pi * (np.arange(n) + .5) / n; r = r / math.cos(math.pi / n); return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)
def outline(sc, P):
    S = iface.placed(sc, P); return [np.array(sc['wall']['rooms'][0], float)] + [ring(s['disc'][:2], s['disc'][2], OPT['seg']) if s['disc'] else np.array(s['rim'][0], float) for s in S], S
def nearest(Q):
    d = 1e9
    for i, A in enumerate(Q):
        for k, B in enumerate(Q):
            if i == k: continue
            for a, b in zip(B, np.roll(B, -1, 0)): e = b - a; t = np.clip((A - a) @ e / (e @ e), 0, 1); d = min(d, np.hypot(*(A - a - t[:, None] * e).T).min())
    return d
class Space:
    def __init__(s, sc, P, off, h, a=0., prev=None):
        s.sc, s.h, s.a = sc, h, a; s.p = OPT['p']; s.off = np.array(off, float); s.P, s.S = outline(sc, P); s.V = np.concatenate(s.P); s.nb = len(s.S); slim.LAY[:] = lay.lengths(a or 0., h, OPT['ratio'], OPT['least'], OPT['top']) if OPT['fac'][:3] == 'lay' else []; s.LAY = list(slim.LAY); s.need = names('BQ', s.nb + 1) if OPT['fac'] == 'rich' else (names(OPT['set'], s.nb + 1) if OPT['set'][:5] != 'split' else ['c'] * (OPT['set'] == 'split') + ['C%d' % m for m in range(4)] * (OPT['set'] == 'splitall') + ['la%d' % j for j in range(len(s.LAY))] + ['Lb%d_%d' % (j, m) for j in range(len(s.LAY)) for m in range(2 if slim.PAIR else 4)]) if OPT['fac'][:3] == 'lay' else ['w' if OPT['fac'] == 'room' else 'c']; s.D = dict(room=1e4, long=1e3, laylong=1e3).get(OPT['fac'], OPT['reach'] * h)
        g = nearest(s.P); s.gap = g; m = max(min(g, h), 1e-9); A, _ = zl.pieces([zl.rot(q, 0., -s.off) for q in s.P], h, 1., OPT['small'] * m, np.concatenate([zl.rot(q, 0., -s.off) for q in s.P if len(q) != 192])); 
        if s.LAY or prev is not None:                                            # strips along the walls, now and before
            m1 = min(s.LAY + (prev.LAY if prev is not None else [])) if s.LAY or prev.LAY else h / 8; A, _ = lay.split(A, np.zeros(len(A)), lay.segs(s.P + ([q for q in prev.P[1:]] if prev is not None else [])) - s.off, h, m1, OPT['wc'], OPT['wk'])
        x, y, s.W, _ = zl.points(A, OPT['nq'], 0., m); s.x = np.stack([x, y], 1) + s.off
        lo = [math.floor((s.V[:, k].min() - off[k]) / h) for k in (0, 1)]; hi = [math.ceil((s.V[:, k].max() - off[k]) / h) + 1 + s.p for k in (0, 1)]; s.lo = lo; s.n1 = [hi[0] - lo[0], hi[1] - lo[1]]; s.nl = 4 * s.nb; s.N = s.nl + len(s.need) * s.n1[0] * s.n1[1]
    def rows(s, X, strain=True):
        """sparse tables: speed x, speed y (and the two strains) of every function at the points"""
        slim.LAY[:] = s.LAY; x, y = X.T; Xj, Yj = xy(x, y); sr, H, o = shapes(s.P, Xj, Yj, s.D, s.V, [s.h], s.need); L = []
        for b in range(s.nb): L += lifts(sr, H, b + 1, s.S[b]['ref'], Xj, Yj)
        L += [z.cut(2) for z in H[1:]]; m = len(x); p = s.p; T = lambda a, b: (a[:, None] * b[None]).reshape((p + 1)**2, -1)
        i, a0, a1, a2 = spl5(x - s.off[0], s.h, p); k, b0, b1, b2 = spl5(y - s.off[1], s.h, p); B = [T(a0, b0), T(a1, b0), T(a0, b1), T(a2, b0), T(a1, b1), T(a0, b2)]
        id0 = ((i - s.lo[0] + np.arange(p + 1)[:, None])[:, None] * s.n1[1] + (k - s.lo[1] + np.arange(p + 1)[:, None])[None]).reshape((p + 1)**2, -1) + s.nl; Q = [[], [], [], []]; I = []; R = []
        for j, z in enumerate(L):
            f = D6(z); I.append(np.full(m, j)); R.append(np.arange(m)); Q[0].append(f[2]); Q[1].append(-f[1]); Q[2].append(f[5] - f[3]); Q[3].append(2 * f[4])
        rr = np.broadcast_to(np.arange(m), id0.shape)
        for q, f in enumerate(s.need):
            z = o[f].c; on = np.broadcast_to(np.abs(z).max(0) > 0, id0.shape); v, vx, vy, xx, xy_, yy = B; I.append((id0 + q * s.n1[0] * s.n1[1])[on]); R.append(rr[on]); u = z[2] * v + z[0] * vy; w = -(z[1] * v + z[0] * vx); Q[0].append(u[on]); Q[1].append(w[on])
            if strain: Q[2].append(((2 * z[5] * v + 2 * z[2] * vy + z[0] * yy) - (2 * z[3] * v + 2 * z[1] * vx + z[0] * xx))[on]); Q[3].append((2 * (z[4] * v + z[1] * vy + z[2] * vx + z[0] * xy_))[on])
        I = np.concatenate(I); R = np.concatenate(R); return [sp.csr_matrix((np.concatenate(q), (R, I)), shape=(m, s.N)) for q in (Q if strain else Q[:2])]
    def build(s, w=None):
        """K = int 2 D:D, M = a int u.u, load a int w.u, a/2 int w^2"""
        s.K = 0; s.M = 0; s.r = np.zeros(s.N); s.c0 = 0.
        for u in range(0, len(s.W), 10000):
            q = slice(u, u + 10000); r = np.sqrt(s.W[q]); T = [sp.diags(r) @ t for t in s.rows(s.x[q])]; s.K = s.K + T[2].T @ T[2] + T[3].T @ T[3]
            if s.a:
                s.M = s.M + s.a * (T[0].T @ T[0] + T[1].T @ T[1])
                if w is not None: v = w(s.x[q]) * r[:, None]; s.r += s.a * (T[0].T @ v[:, 0] + T[1].T @ v[:, 1]); s.c0 += .5 * s.a * (v**2).sum()
        s.A = (s.K + s.M).tocsr() if s.a else s.K.tocsr()
        d = s.A.diagonal(); i = np.flatnonzero(d > 1e-24 * d.max()); s.i = i; s.q = 1 / np.sqrt(d[i]); A = s.A[i][:, i].toarray() * s.q * s.q[:, None]; n = 3 * s.nb; s.f = np.arange(n); s.A2 = A; s.ch = sl.cho_factor(A[n:, n:] + OPT['ridge'] * np.eye(len(i) - n), check_finite=False); return s
    def lost(s):
        """energy of the old flow that no function of the new place can hold"""
        M = s.M.tocsr()[s.i][:, s.i].toarray(); q = 1 / np.sqrt(np.maximum(np.diag(M), 1e-300)); M = M * q * q[:, None]; r = s.r[s.i] * q; c = sl.cho_factor(M + 1e-12 * np.eye(len(M)), check_finite=False); y = sl.cho_solve(c, r); return s.c0 - r @ y + .5 * y @ (M @ y)
    def solve(s, U, load=0.):
        """U (3 bodies, columns) speeds; load: factor of the old flow in each column -> coefficients, force on the fluid"""
        n = 3 * s.nb; U = np.atleast_2d(U); ld = np.asarray(load) * np.ones(U.shape[1]); r = (s.r[s.i] * s.q)[:, None] * ld; z = np.zeros((len(s.i), U.shape[1])); z[:n] = U / s.q[:n, None]; b = r[n:] - s.A2[n:, :n] @ z[:n]; y = sl.cho_solve(s.ch, b)
        for _ in range(2): y += sl.cho_solve(s.ch, b - s.A2[n:, n:] @ y)
        z[n:] = y; F = (s.A2[:n] @ z - r[:n]) / s.q[:n, None]; C = np.zeros((s.N, U.shape[1])); C[s.i] = z * s.q[:, None]; return C, F
    def at(s, X, C):
        o = np.zeros((len(X), 2))
        for u in range(0, len(X), 10000): t = s.rows(X[u:u + 10000], False); o[u:u + 10000, 0] = t[0] @ C; o[u:u + 10000, 1] = t[1] @ C
        return o
def old(sp_, C, q):
    """old flow, the old rigid speed inside the old bodies"""
    def w(X):
        o = np.zeros((len(X), 2)); t = iface.solid_at(sp_.S, X); room = iface.inpoly(sp_.sc['wall']['rooms'][0], X); m = (t < 0) & room
        if m.any(): o[m] = sp_.at(X[m], C)
        for i in np.unique(t[t >= 0]): b = sp_.S[i]['body']; o[t == i] = iface.rigid(X[t == i], sp_.S[i]['ref'], q[b])
        return o
    return w
def path(sc, h=1., off=(0., 0.), dt=.01, steps=10, frame=0):
    """marches given paths (backward Euler; old flow at the same point). frame=1: the lattice moves with body 0 (control)"""
    nb = iface.nbody(sc); a = sc['rho'] / dt; P = iface.pose(sc, 0.); q = iface.rate(sc, 0.); S = Space(sc, P, off, h).build(); C = S.solve(q.reshape(-1, 1))[0][:, 0]; out = {k: [] for k in ('t', 'F', 'K', 'Kw', 'Kd', 'D', 'P', 'n', 'lost', 'EG', 'mG', 'lay', 'size')}
    for n in range(1, steps + 1):
        t = n * dt; P = iface.pose(sc, t); qn = iface.rate(sc, t); of = np.array(off) + (P[0, :2] if frame else 0); N = Space(sc, P, of, h, a, S if OPT['fac'][:3] == 'lay' else None).build(old(S, C, q)); x, F = N.solve(qn.reshape(-1, 1), 1.); x = x[:, 0]; F = F[:, 0]
        K = .5 * dt * (x @ (N.M @ x)); Kw = N.c0 * dt; Kd = K + Kw - dt * (N.r @ x); D = x @ (N.K @ x)
        for k, v in zip(out, (t, F.tolist(), K, Kw, Kd, D, float(F @ qn.reshape(-1)), len(N.i), N.lost() * dt, (F - N.solve(np.zeros((3 * N.nb, 1)), 1.)[1][:, 0]).tolist(), (-N.solve(np.zeros((3 * N.nb, 1)), 1.)[1][:, 0]).tolist(), N.LAY, float((x[N.i]**2 / N.q**2).sum()))): out[k].append(v)
        S, C, q = N, x, qn
    return out
if __name__ == '__main__':
    import fresh
    kw = dict(z.split('=') for z in sys.argv[3:]); OPT.update(p=int(kw.get('p', 2)), fac=kw.get('fac', 'room'), nq=int(kw.get('nq', 8)), small=float(kw.get('small', .1)), reach=float(kw.get('reach', 2)), ratio=float(kw.get('ratio', 4)), least=float(kw.get('least', 1 / 16)), set=kw.get('set', 'Lay'), wk=float(kw.get('wk', 2)), wc=float(kw.get('wc', 1)), top=float(kw.get('top', .5)), ridge=float(kw.get('ridge', 1e-13)))
    LT = [tuple(fresh.OFF), (.37, .21), (.05, .62), (.5, .9), (.71, .13), (.93, .48)]; out = open(sys.argv[2], 'a')
    if sys.argv[1] == 'acc':
        for key in kw['key'].split(','):
            for h in map(float, kw['h'].split(',')):
                for il in range(int(kw.get('lat', 6))):
                    sc, o0 = fresh.get(key); of = o0 if il == 0 else np.array(LT[il]) * h
                    for a in map(float, kw.get('a', '0').split(',')):
                        t = time.time()
                        try: S = Space(sc, np.zeros((iface.nbody(sc), 3)), of, h, a).build(); r = dict(R=S.solve(np.eye(3 * S.nb))[1].tolist(), n=len(S.i), pts=len(S.W), lay=S.LAY, held=iface.held(S.A[S.i][:, S.i]))
                        except Exception as e: r = dict(stop=repr(e)[:100])
                        r.update(key=key, h=h, lat=il, a=a, p=OPT['p'], fac=OPT['fac'], nq=OPT['nq'], pair=slim.PAIR, opt={k: OPT[k] for k in ('reach', 'ratio', 'least', 'set', 'wk', 'wc', 'top', 'ridge')}, t=round(time.time() - t, 1)); out.write(json.dumps(r) + '\n'); out.flush(); print(key, h, il, a, r.get('n'), r.get('stop', ''), np.diag(np.array(r['R'])) if 'R' in r else '', r['t'], flush=True)
    if sys.argv[1] == 'path':
        for h in map(float, kw['h'].split(',')):
            N = int(kw['N']); t = time.time(); il = int(kw.get('lat', 0)); of = LT[0] if il == 0 else np.array(LT[il]) * h; r = path(fresh.trip(kw['case']), h, of, 1. / N, int(kw.get('steps', N)), int(kw.get('frame', 0)))
            r.update(case=kw['case'], N=N, h=h, lat=il, p=OPT['p'], fac=OPT['fac'], nq=OPT['nq'], pair=slim.PAIR, opt={k: OPT[k] for k in ('reach', 'ratio', 'least', 'set', 'wk', 'wc', 'top', 'ridge')}, frame=int(kw.get('frame', 0)), sec=round(time.time() - t)); out.write(json.dumps(r) + '\n'); out.flush(); b = [k - w + d + (D - P) / N for k, w, d, D, P in zip(*(r[z] for z in ('K', 'Kw', 'Kd', 'D', 'P')))]; print(kw, h, r['sec'], 'balance', max(map(abs, b)) / max(r['K']), r['F'][:3], flush=True)
