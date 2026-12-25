"""python mo.py scene arm h steps out : a body on a given path, first order in time, mass 1; force on every mover at every step"""
import sys, json, time, numpy as np, ga, fo, cases


def inside(q, x, y):
    if isinstance(q, ga.Disc): return np.hypot(x - q.c[0], y - q.c[1]) < q.R
    V = q.V; m = np.ones(len(x), bool)
    for i in range(len(V)): a, b = V[i], V[(i + 1) % len(V)]; m &= (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) > 0
    return m


def velocity(st, x, y):
    """the old step's velocity at points; inside an old body its rigid motion"""
    sc, X, Y, h, lat, lift, xl, cm, cf = st; F = fo.Fields(sc, x, y, h); nm = 3 * sc.nm; u = np.zeros((len(x), 2))
    if lift == 'film': G = np.concatenate([F.film, F.chi]); c = np.concatenate([cm, cf])
    elif lift == 'old': G = F.old; c = cm
    else: G = np.concatenate([F.old, F.film - F.old, F.chi]); c = np.concatenate([cm, cf])
    u += np.einsum('g,gkp->pk', c, G[:, :2])
    ci, cj = np.searchsorted(X, x, side='right') - 1, np.searchsorted(Y, y, side='right') - 1; hx, hy = X[ci + 1] - X[ci], Y[cj + 1] - Y[cj]
    if lat == 'Q2':
        a, _ = fo.q2((x - X[ci]) / hx); b, _ = fo.q2((y - Y[cj]) / hy); N = np.einsum('pi,pj->pij', a, b).reshape(-1, 9) * F.w2[0][:, None]
        my = 2 * len(Y) - 1; nd = ((2 * ci[:, None, None] + np.arange(3)[None, :, None]) * my + 2 * cj[:, None, None] + np.arange(3)).reshape(-1, 9); T = (2 * len(X) - 1) * my
        u[:, 0] += (N * xl[nd]).sum(1); u[:, 1] += (N * xl[nd + T]).sum(1)
    else:
        k = lat; KX, KY = [np.concatenate([Z[0] - (Z[1] - Z[0]) * np.arange(k, 0, -1), Z, Z[-1] + (Z[-1] - Z[-2]) * np.arange(1, k + 1)]) for Z in (X, Y)]
        A, B = fo.spl_1d(KX, k, ci + k, x), fo.spl_1d(KY, k, cj + k, y); W2 = ga.mul(F.w2, F.w2); f = lambda d, e: np.einsum('pi,pj->pij', A[d], B[e]).reshape(len(x), -1); nd = ((ci[:, None, None] + np.arange(k + 1)[None, :, None]) * (len(Y) - 1 + k) + cj[:, None, None] + np.arange(k + 1)).reshape(len(x), -1); c = xl[nd]
        P = (f(0, 0) * c).sum(1); u[:, 0] += W2[2] * P + W2[0] * (f(0, 1) * c).sum(1); u[:, 1] -= W2[1] * P + W2[0] * (f(1, 0) * c).sum(1)
    for b in range(sc.nm):
        q = sc.mov[b][0][0]; m = inside(q, x, y); v = cm[3 * b:3 * b + 3]; u[m, 0] = v[0] - v[2] * (y[m] - q.c[1]); u[m, 1] = v[1] + v[2] * (x[m] - q.c[0])
    return u


def path(k):
    """scene at rest and the displacement of the movers at time t in [0, 2]"""
    s = lambda t: .5 * (1 - np.cos(np.pi * t))
    if k == 'osc': return cases.C['c1'](1.01), lambda t: [(0, -s(t), 0)]
    if k == 'lid': return cases.C['lid4'](1.01), lambda t: [(0, -s(t) * 1.2335, 0)]                      # lowest place: gap 0.01 at both edges (checked at the start)
    if k == 'tip': return cases.C['tip'](1.01), lambda t: [(0, -s(t), 0)]
    if k == 'pair': return cases.C['c2'](.31), lambda t: [(.15 * s(t), -.3 * s(t), 0), (-.15 * s(t), -.3 * s(t), 0)]
    if k == 'slide': return cases.C['c1'](.02), lambda t: [(1.5 * t, 0, 0)]


if __name__ == '__main__':
    k, a, h, ns, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; sc0, p = path(k); dt = 2 / ns; T = time.time(); kw = fo.ARMS[a]
    if k == 'lid':
        q = sc0.mov[0][0][0]; y1 = 1.8 + np.sqrt((1.9 + .01)**2 - 1.35**2); d = q.c[1] - y1; s = lambda t: .5 * (1 - np.cos(np.pi * t)); p = lambda t: [(0, -d * s(t), 0)]
    X, Y = fo.lines(sc0.L[0], h, .37), fo.lines(sc0.L[1], h, .21); st = None; O = []
    for n in range(1, ns + 1):
        P0, P1 = np.array(p((n - 1) * dt)), np.array(p(n * dt)); sc = sc0.moved(P1); cm = ((P1 - P0) / dt).ravel(); r = fo.Rig(sc, X, Y, h)
        ut = np.zeros((*r.sh, 2)) if st is None else velocity(st, r.x.ravel(), r.y.ravel()).reshape(*r.sh, 2)
        if st is None:                                                          # start from the steady flow of the first step's velocity
            Q = r.resist(**kw, info=True); y = r.sys; am = cm
        else: Q = r.resist(**kw, rdt=1 / dt, ut=ut, info=True); y = r.sys; am = np.append(cm, 1.)
        z = y['z'] @ am; xl = np.zeros(y['nt']); xl[y['act']] = z[:y['n']]; cf = z[y['n']:y['n'] + len(y['dl'])] / y['dl']; F = (Q @ am)[:len(cm)]
        if n == 2: v = velocity((sc, X, Y, h, y['lat'], y['lift'], xl, cm, cf), r.x.ravel()[:50], r.y.ravel()[:50])
        st = (sc, X, Y, h, y['lat'], y['lift'], xl, cm, cf); steady = r.resist(**kw)[:len(cm), :len(cm)] @ cm
        O.append(dict(t=n * dt, F=F.tolist(), Fs=steady.tolist(), v=cm.tolist(), bits=int(r.nb), res=float(r.res))); json.dump(dict(scene=k, arm=a, h=h, steps=ns, o=O), open(out, 'w'))
        if n < 6 or n % 16 == 0: print(k, a, h, ns, n, 'F', np.round(F, 4), 'quasi-steady', np.round(steady, 4), 'bits', r.nb, 'res %.0e' % r.res, '%.0f s' % (time.time() - T), flush=True)
