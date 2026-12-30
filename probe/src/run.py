"""run.py key=value ... : one JSON line. scene=open | gap | shell | trio"""
import sys, json, time
from scenes import *
import scipy.linalg as la, trio
def ev(v):
    for f in (json.loads, float):
        try: return f(v)
        except Exception: pass
    return v
def poise(g, kind):                              # flow under a still rigid plate, driven along the gap; pressure harmonic in the plane; exact
    def f(x):
        X, Y, z = x.T; k = .8
        if kind == 'fluxP': p = np.zeros((10, len(x))); p[0] = X * X - Y * Y; px = 2 * X, 2 + 0 * X, 0 * X; py = -2 * Y, 0 * X, -2 + 0 * X
        else: e = np.exp(k * X) ; s, c = np.sin(k * Y), np.cos(k * Y); px = k * e * s, k * k * e * s, k * k * e * c; py = k * e * c, k * k * e * c, -k * k * e * s
        i = z < g; q = i * z * (g - z) / 2 * (6 / g**2); d = i * (g / 2 - z) * (6 / g**2); u = np.zeros((len(x), 3)); G = np.zeros((len(x), 3, 3))
        for a, t in enumerate((px, py)): u[:, a] = q * t[0]; G[:, a, 0] = q * t[1]; G[:, a, 1] = q * t[2]; G[:, a, 2] = d * t[0]
        return u, G
    return f
def build(o):
    p, h, hb, n = o['p'], o['h'], o['hb'], o['n']; sc = o['scene']; none = lambda x, z: None
    if sc == 'open':
        e = o['eps']; Q = turn([1, 2, 3], .6) if o['turn'] else np.eye(3); c = np.array([.13, .21, .17]); S = 2.; lo, hi = -1.5, 2.
        L = np.linspace(-S, S, int(round(4 / .5)) + 1); lz = np.unique(np.r_[np.linspace(lo, -e / 2, max(2, int(np.ceil((-e / 2 - lo) / .5))) + 1), np.linspace(-e / 2, e / 2, max(1, int(np.ceil(e / .5))) + 1), np.linspace(e / 2, hi, max(2, int(np.ceil((hi - e / 2) / .5))) + 1)])
        P = tiles([L, L, lz], (n, n, n), Q, c, lambda m: 'fade' if abs(m[2]) < e / 2 else 'coat' if m[2] < 0 else 'room', lambda z: 1.)
        cr = np.array([[a, b, d] for a in (-S, S) for b in (-S, S) for d in (-e / 2, hi)]) @ Q.T + c; kr = lattice(cr.min(0), cr.max(0), h, p); fams = [dict(frame=0, kind=0, knots=kr, p=p), dict(frame=1, kind=0, knots=[knots(-S, S, hb, p), knots(-S, S, hb, p), knots(lo, e / 2, hb, p)], p=p)]
        fr = [(np.eye(3), np.zeros(3)), (Q, c)]
        def phi(x, z):
            w = hcut(lin(Q[:, 2] / e, c @ Q[:, 2] / e - .5, x)); 
            if z == 'coat': w = one(len(x))
            if z == 'room': w = one(len(x), 0.)
            if o['alone']: return [one(len(x), float(z != 'coat')), 0 * w] if o['alone'] == 1 else [0 * w, one(len(x), float(z != 'room'))]
            return [one(len(x)) - w, w]
        F = {'trig16': trig(16.), 'trig8': trig(8.), 'trig5': trig(5., seed=3), 'poly': poly()}; return Space(fr, fams), P, phi, F, {k: None for k in F}, [[0], [1]]
    if sc == 'pair':                               # two flat bodies with unlike grids, eps of water between, one smooth flow through all; add=1: the room's grid lies under everything with factor 1
        e = o['eps']; Q = turn([1, 2, 3], .6); Q2 = Q @ turn([0, 0, 1], .5 if o['turn'] else 0.); c = np.array([.13, .21, .17]); S = 2.; L = np.linspace(-S, S, 9); lz = np.r_[np.linspace(-1.5, 0, 4) - e / 2, [0.] if e > .5 else [], np.linspace(0, 1.5, 4) + e / 2]; nb = o['nb']
        P = tiles([L, L, lz], (n, n, 4), Q, c, lambda m: 'fade' if abs(m[2]) < e / 2 else 'one' if m[2] < 0 else 'two', lambda z: 1. if z == 'fade' else nb)
        cr = np.array([[a, b, d] for a in (-S, S) for b in (-S, S) for d in (-1.5 - e / 2, 1.5 + e / 2)]) @ Q.T; D2 = cr @ Q2; kr = lattice((cr + c).min(0), (cr + c).max(0), h, p)
        fams = [dict(frame=1, kind=0, knots=[knots(-S, S, hb, p)] * 2 + [knots(-1.5 - e / 2, e / 2, hb, p)], p=p), dict(frame=2, kind=0, knots=[knots(D2[:, d].min(), D2[:, d].max(), hb, p) for d in (0, 1)] + [knots(-e / 2, 1.5 + e / 2, hb, p)], p=p)] + ([dict(frame=0, kind=0, knots=kr, p=p)] if o['add'] else []); fr = [(np.eye(3), np.zeros(3)), (Q, c), (Q2, c)]
        def phi(x, z): w = hcut(lin(Q[:, 2] / e, c @ Q[:, 2] / e - .5, x)) if z == 'fade' else one(len(x), float(z == 'one')); return [w, one(len(x)) - w] + ([one(len(x))] if o['add'] else [])
        F = {'trig16': trig(16.), 'trig8': trig(8.), 'trig5': trig(5., seed=3), 'poly': poly()}; return Space(fr, fams), P, phi, F, {k: None for k in F}, [[0], [1]] if not o['add'] else [[2], [0, 1]]
    if sc == 'joined':                             # a flat body, rigid head (X < 0) welded to a soft tail (X > 0), over a flat soft body; eps of water between; known flow, rigid in the head
        e = o['eps']; Q = turn([1, 2, 3], .6); Q2 = Q @ turn([0, 0, 1], .5); c = np.array([.13, .21, .17]); S = 2.; L = np.linspace(-S, S, 9); lz = np.r_[np.linspace(-1.5, 0, 4) - e / 2, [0.] if e > .5 else [], np.linspace(0, 1.5, 4) + e / 2]; ad = o['add']; T = 1.
        P = tiles([L, L, lz], (n, n, 4), Q, c, lambda m: 'fade' if abs(m[2]) < e / 2 else 'low' if m[2] < 0 else 'head' if m[0] < 0 else 'tail', lambda z: 1. if z != 'head' else 1e7)
        cr = np.array([[a, b, d] for a in (-S, S) for b in (-S, S) for d in (-1.5 - e / 2, 1.5 + e / 2)]) @ Q.T; D2 = cr @ Q2; kr = lattice((cr + c).min(0), (cr + c).max(0), h, p); kx = knots(-S, S, hb, p); up = [np.sort(np.r_[kx, [0.] * (o['weld'] - 1)]), knots(-S, S, hb, p)] + [knots(-e / 2, 1.5 + e / 2, hb, p)]
        fams = [dict(frame=2, kind=0, knots=[knots(D2[:, d].min(), D2[:, d].max(), hb, p) for d in (0, 1)] + [knots(-1.5 - e / 2, e / 2, hb, p)], p=p), dict(frame=1, kind=0, knots=[knots(-S, S, 9., 2)] * 2 + [knots(-e / 2, 1.5 + e / 2, 9., 2)], p=2), dict(frame=1, kind=0, knots=up, p=p)] + ([dict(frame=0, kind=0, knots=kr, p=p)] if ad else []); fr = [(np.eye(3), np.zeros(3)), (Q, c), (Q2, c)]
        if ad > 2: fams = [fams[0], fams[2]] + [dict(frame=0, kind=0, knots=kr, p=p)] * {3: 3, 4: 1, 5: 0}[ad]
        def phi(x, z):
            u = one(len(x)) - hcut(lin(Q[:, 2] / e, c @ Q[:, 2] / e - .5, x)) if z == 'fade' else one(len(x), float(z != 'low'))
            if ad > 2: low = one(len(x)) - u; return [low, u] + {3: [one(len(x)), low, u], 4: [one(len(x))], 5: []}[ad]        # no parts, no six motions: stiffness alone makes the head rigid
            v = hcut(lin(Q[:, 0] / T, c @ Q[:, 0] / T, x)); low, head = one(len(x)) - u, mul(u, v); tail = u - head
            return [low, head, tail] + ([low + tail] if ad else [])      # the common lattice carries every share of matter that can strain (and the water's own, none here)
        def flow(g):
            def f(x):
                X = lin(Q[:, 0], c @ Q[:, 0], x); X[:, X[0] <= 0] = 0; X3 = mul(X, mul(X, X)); r = [lin(np.eye(3)[i], 0, x) for i in range(3)]; q = sum(mul(t, t) for t in r); W = [.3, -.2, .4]; V = cross([.5, .2, -.3], x); return curlpot([.3 * mul(X3, a) + .5 * V[i] - .5 * W[i] * q for i, a in enumerate(g.pot(x))])
            return f
        F = {'tail16': flow(trig(16.)), 'tail8': flow(trig(8.)), 'tail5': flow(trig(5., seed=3))}; return Space(fr, fams), P, phi, F, {k: None for k in F}, {0: [[0], [1, 2]], 1: [[3], [0, 1, 2]], 3: [[2], [0, 1, 3, 4]], 4: [[2], [0, 1]], 5: [[0], [1]]}[ad]
    if sc == 'gap':
        g = o['eps']; Q = turn([0, 0, 1], .5 if o['turn'] else 0.); c = np.array([.13, .21, 0.]); S = 2.; top = g + 1.5; L = np.linspace(-S, S, 9); lz = np.r_[np.linspace(0, g, max(1, int(np.ceil(g / .5))) + 1), g + np.array([.5, 1., 1.5])]
        P = tiles([L, L, lz], (n, n, n), Q, c, lambda m: 'fade' if m[2] < g else 'body', lambda z: 1.)
        cr = np.array([[a, b, d] for a in (-S, S) for b in (-S, S) for d in (0., g)]) @ Q.T + c; kr = lattice(cr.min(0), cr.max(0), h, p); kr[2] = np.r_[[0.] * p, h * np.arange(0, int(np.ceil(g / h)) + 1), [h * np.ceil(g / h)] * p]
        def dead(m, sh): z = np.zeros(sh, bool); z[:, :, :1 if m == 2 else 2] = True; return z
        kz = lambda a, b: np.r_[[0.] * p, [0.], [g] * 2, g + hb * np.arange(1, int(1.5 / hb)), [top] * (p + 1)]
        side = [knots(-S, S, hb, p)] * 2; fams = [dict(frame=0, kind=0, knots=kr, p=p, dead=dead)]; fr = [(np.eye(3), np.zeros(3)), (Q, c)]; form = o['form']
        if form == 'soft': fams += [dict(frame=1, kind=0, knots=side + [kz(0, 0)], p=p)]
        else:                                      # rigid body: known motion, way^2 x splines, and (form 'lift+') slopes of scalars
            fams += [dict(frame=1, kind=0, knots=side + [knots(0, g, hb, p)], p=p)]
            if form == 'lift+': fams += [dict(frame=1, kind=1, knots=side + [knots(0, g, hb, p)], p=p)]
        qf = o['fade'][-1] == 'q'
        if qf and form == 'soft': fams += [dict(frame=1, kind=0, knots=side + [knots(0, g, hb, p)], p=p)]
        def phi(x, z):
            s = lin([0, 0, -1 / g], -1, x); d = lin([0, 0, -1], -g, x)
            if o['fade'][:5] == 'quart' and z == 'fade': s = trio.quart(d, [lin([0, 0, 1], 0, x)], o['W'])
            w = hcut(s) if z == 'fade' else one(len(x)); f = [one(len(x)) - w]
            if o['alone'] == 1: return [one(len(x), float(z == 'fade'))] + [0 * w] * (len(fams) - 1)
            if o['alone'] == 2: return [0 * w, one(len(x))] + [0 * w] * (len(fams) - 2)
            if form == 'soft': t = s[0]; v = (t < 1) & (z == 'fade'); return f + [w] + ([mul(d, comp(s, v * t * (1 - t)**2, v * (1 - t) * (1 - 3 * t), v * (6 * t - 4)))] if qf else [])
            f += [mul(w, mul(d, d)) * (z == 'fade')]; return f + ([w] if form == 'lift+' else [])
        k = 2 * np.pi / 8
        if form == 'soft': F = {'smooth16': trig(16., True), 'smooth': trig(8., True), 'slide': film(g, 'slide', k), 'squeeze': film(g, 'squeeze', k), 'slideP': film(g, 'slideP', k), 'squeezeP': film(g, 'squeezeP', k), 'spinP': film(g, 'spinP', k), 'fluxP': poise(g, 'fluxP'), 'flux': poise(g, 'flux')}; known = {q: None for q in F}
        else:
            F = {q: film(g, q, k) for q in ('slideP', 'squeezeP', 'spinP')}; F.update({q: poise(g, q) for q in ('fluxP', 'flux')}); known = {q: None for q in F}
            def kn(q):
                def f(x, z):
                    X, Y, Z = (lin(np.eye(3)[i], 0, x) for i in range(3)); w = phi_w(x, z); A = {'slideP': [None, mul(w, Z - one(len(x), g)), None], 'squeezeP': [.5 * mul(w, Y), -.5 * mul(w, X), None], 'spinP': [None, None, -.5 * mul(w, mul(X, X) + mul(Y, Y))]}[q]; return curlpot(A)
                return f
            phi_w = lambda x, z: hcut(lin([0, 0, -1 / g], -1, x)) if z == 'fade' else one(len(x))
            for q in ('slideP', 'squeezeP', 'spinP'): known[q] = kn(q)
        return Space(fr, fams), P, phi, F, known, [[0], list(range(1, len(fams)))]
    if sc == 'shell':                              # ball in a still ball-shaped room: exact slow flow, gap eps
        g = o['eps']; R1 = o['R']; R2 = R1 + g; Q = turn([1, 2, 3], .6); m = o['m']; a = np.linspace(-1, 1, m + 1); gx, gw = gauss(n); P = []; ls = np.linspace(R1, R2, max(1, int(np.ceil(g / .5))) + 1)
        for f in range(6):
            for i in range(m):
                for j in range(m):
                    A, B_ = np.meshgrid(a[i] + (a[i + 1] - a[i]) * gx, a[j] + (a[j + 1] - a[j]) * gx, indexing='ij'); W = np.outer(gw, gw).ravel() * (2 / m)**2 * (np.pi / 4)**2; A, B_ = np.tan(A.ravel() * np.pi / 4), np.tan(B_.ravel() * np.pi / 4); q2 = 1 + A * A + B_ * B_; J = (1 + A * A) * (1 + B_ * B_) / q2**1.5
                    v = np.stack([np.ones_like(A), A, B_], 1) / np.sqrt(q2)[:, None]; v = np.roll(v, f % 3, 1) * (1 - 2 * (f // 3))
                    for r0, r1 in zip(ls[:-1], ls[1:]): r = r0 + (r1 - r0) * gx; x = (v[:, None] * r[:, None]).reshape(-1, 3); w = (W[:, None] * J[:, None] * r**2 * gw * (r1 - r0)).ravel(); P.append((x, w, np.ones(len(x)), 'fade'))
        fr = [(np.eye(3), np.array([.13, .21, .17])), (Q, np.zeros(3))]; kr = [np.r_[[-np.ceil((R2 + .3) / h) * h] * p, h * np.arange(-np.ceil((R2 + .3) / h), np.ceil((R2 + .3) / h) + 1), [np.ceil((R2 + .3) / h) * h] * p]] * 3; ko = [knots(-R2, R2, hb, p)] * 3
        fams = [dict(frame=0, kind=0, knots=kr, p=p), dict(frame=1, kind=0, knots=ko, p=p)] + ([dict(frame=1, kind=1, knots=ko, p=p)] if o['form'] == 'lift+' else []); Z0 = np.zeros(3)
        def fac(x): r = radius(x, Z0); d1 = r - one(len(x), R1); d2 = one(len(x), R2) - r; w = hcut(d1 / g); return w, d1, d2
        def phi(x, z): w, d1, d2 = fac(x); return [mul(one(len(x)) - w, mul(d2, d2)), mul(w, mul(d1, d1))] + ([w] if o['form'] == 'lift+' else [])
        F = {}; known = {}
        for q, (V, W) in {'move': ([.3, .5, .8], Z0), 'turn': (Z0, [.3, .5, .8])}.items():
            F[q] = shellflow(R1, R2, V, W); V, W = np.array(V, float), np.array(W, float)
            def k(x, z, V=V, W=W): w = fac(x)[0]; X = [lin(np.eye(3)[i], 0, x) for i in range(3)]; r2 = sum(mul(t, t) for t in X); return curlpot([.5 * mul(w, c) - .5 * W[i] * mul(w, r2) for i, c in enumerate(cross(V, x))])
            known[q] = k
        return Space(fr, fams), P, phi, F, known, [[0], list(range(1, len(fams)))]
    if sc == 'trio': return trio.build(o)
def main(a):
    o = dict(scene='open', eps=.5, h=1., hb=.5, p=3, n=4, turn=1, alone=0, form='soft', al=1., R=1.5, m=8, lam=[1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-6], refine=0, eig=1, cg=1, naive=0, fade='min', W=1., add=0, nb=1., weld=1)
    o.update({k: ev(v) for k, v in (t.split('=') for t in a)}); t0 = time.time(); S, P, phi, F, known, grp = build(o); nm = list(F); fl = [F[k] for k in nm]; kn = [known[k] for k in nm]; row = dict(o); row.update(N=S.N, flows=nm); lam = o['lam']
    if o['naive']:                                 # each side fitted by itself on all it touches, then blended
        X = np.zeros((S.N, len(nm)))
        for al in (1, 2):
            o['alone'] = al; Sa, P, ph, *_ = build(o); K, b, c, _ = assemble(Sa, P, ph, fl, kn, o['al']); a0, a1 = Sa.span[al - 1]; X[a0:a1] = solve(Sa, K, b, (1e-10,), 5)[0][a0:a1]; z = errors(Sa, P, ph, fl, kn, o['al'], [X * ((np.arange(S.N) >= a0) & (np.arange(S.N) < a1))[:, None]])
            q = [v for k, v in z.items() if k == 'fade' or k == ('room' if al == 1 else 'coat') or (al == 2 and k == 'body')]; q = sum(q); row['fit%d' % al] = [float(np.sqrt(v[0] / v[1])) if v[1] else 0 for v in q[0]]
        if o['naive'] == 2:                        # instead: both read the SAME potential at the splines' own places
            for i, f in enumerate(S.fams):
                Q_, c_ = S.fr[f['frame']]
                for m in range(3):
                    g_ = []; M_ = []
                    for d in range(3):
                        q = p_ = f['p'] - (d == m); k = f['knots'][d][1:-1] if d == m else f['knots'][d]; t = np.array([k[j + 1:j + q + 1].mean() for j in range(len(k) - q - 1)]); A_ = np.zeros((len(t), len(t)))
                        for r_, y in enumerate(t): v = np.zeros((3, q + 1)); a_ = spl(k, len(k), q, y, v); A_[r_, a_:a_ + q + 1] = v[0]
                        g_.append(t); M_.append(np.linalg.inv(A_))
                    x_ = np.stack(np.meshgrid(*g_, indexing='ij'), -1).reshape(-1, 3) @ Q_.T + c_
                    for j, fl_ in enumerate(fl):
                        v = sum(Q_[a, m] * p[0] for a, p in enumerate(fl_.pot(x_))).reshape([len(t) for t in g_]); X[S.off[i, m]:S.off[i, m] + v.size, j] = np.einsum('ai,bj,ck,ijk->abc', *M_, v, optimize=True).ravel()
        o['alone'] = 0; xs = [X]; S, P, phi, *_ = build(o); row['npt'] = sum(len(t[0]) for t in P); lam = [0]
    else:
        K, b, c, npt = assemble(S, P, phi, fl, kn, o['al']); row['npt'] = npt; row['tset'] = time.time() - t0; xs = solve(S, K, b, lam, o['refine']); row['live'] = len(S.idx); row['nnz'] = S.nnz
        if o['cg']: row['cg'] = pcg(S, grp); row['cgd'] = pcg(S, None) if o['cg'] > 1 else None
        if o['eig']: w = la.eigvalsh(S.A); row['small'] = float('%.3g' % w[w > 1e-12 * w[-1]][0]); row['eig'] = [int((w < t).sum()) for t in (1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)]; row['emax'] = float(w[-1])
    z = errors(S, P, phi, fl, kn, o['al'], xs); T = sum(z.values()); M = np.max([v[..., 4:6] for v in z.values()], 0)
    row['err'] = {k: [float('%.3g' % (100 * np.sqrt(T[i, j, 0] / T[i, j, 1]))) for i in range(len(xs))] for j, k in enumerate(nm)}            # % of the exact flow's energy norm, by helper size
    i = lam.index(1e-10) if 1e-10 in lam else 0
    row['zone'] = {k: {q: float('%.3g' % (100 * np.sqrt(z[q][i, j, 0] / T[i, j, 1]))) for q in z} for j, k in enumerate(nm)}; row['own'] = {k: {q: float('%.3g' % (100 * np.sqrt(z[q][i, j, 0] / max(z[q][i, j, 1], 1e-300)))) for q in z} for j, k in enumerate(nm)}
    row['speed'] = {k: float('%.3g' % (100 * np.sqrt(T[i, j, 2] / T[i, j, 3]))) for j, k in enumerate(nm)}; row['top'] = {k: float('%.3g' % (100 * M[i, j, 0] / M[i, j, 1])) for j, k in enumerate(nm)}; row['cond'] = {q: float('%.3g' % z[q][i, 0, 6]) for q in z}; row['t'] = round(time.time() - t0, 1); print(json.dumps(row), flush=True)
    if hasattr(S, 'after'): print(json.dumps(S.after(xs[i], fl, nm)), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
