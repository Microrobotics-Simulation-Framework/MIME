"""Plane rig: a disc over a floor in a box. Velocity = curl of a wall lift (cubic across the gap, carrying each wall's
potential and slope; one free level) + weight x lattice Q2 velocity held by vertex-hat rows.
Arms:  O  lift and level only
       T  + lattice part everywhere, hat rows
       M  + lattice part times a mask that is zero where (distance to floor + distance to disc) < GM cells, hat rows
       Y  as M with a yes/no mask (control for the crossing test: it must step)
       Z  as T, but a lattice function is dropped whole when the mask at its node is under one half (control: must step)
       B  + curl(weight^2 x lattice splines), no rows (zero divergence at every point: the reference set)
Steady, viscosity 1. The far walls carry the lift's own velocity as data (the same in every arm).
Usage: python fm.py films OUT NCELL | python fm.py cross OUT NCELL ARM | python fm.py spec OUT NCELL
"""
import sys, json, math
import numpy as np
import kx

R = 1.5; LB = 8.0; CX = 4.37; GM = 1.0


class J:
    """value, gradient and second derivatives of a scalar field at points"""
    def __init__(s, v, gx=0., gy=0., xx=0., xy=0., yy=0.):
        z = np.zeros_like(np.asarray(v, float)); s.v = v + z; s.gx = gx + z; s.gy = gy + z; s.xx = xx + z; s.xy = xy + z; s.yy = yy + z
    def __add__(s, o):
        o = o if isinstance(o, J) else J(o + 0 * s.v); return J(s.v + o.v, s.gx + o.gx, s.gy + o.gy, s.xx + o.xx, s.xy + o.xy, s.yy + o.yy)
    __radd__ = __add__
    def __neg__(s): return J(-s.v, -s.gx, -s.gy, -s.xx, -s.xy, -s.yy)
    def __sub__(s, o): return s + (-o if isinstance(o, J) else -o)
    def __rsub__(s, o): return (-s) + o
    def __mul__(s, o):
        if not isinstance(o, J): return J(s.v * o, s.gx * o, s.gy * o, s.xx * o, s.xy * o, s.yy * o)
        return J(s.v * o.v, s.gx * o.v + s.v * o.gx, s.gy * o.v + s.v * o.gy, s.xx * o.v + 2 * s.gx * o.gx + s.v * o.xx,
                 s.xy * o.v + s.gx * o.gy + s.gy * o.gx + s.v * o.xy, s.yy * o.v + 2 * s.gy * o.gy + s.v * o.yy)
    __rmul__ = __mul__
    def fun(s, f, f1, f2):
        """f(s) with first and second derivative values f1, f2"""
        return J(f, f1 * s.gx, f1 * s.gy, f2 * s.gx ** 2 + f1 * s.xx, f2 * s.gx * s.gy + f1 * s.xy, f2 * s.gy ** 2 + f1 * s.yy)
    def inv(s): return s.fun(1 / s.v, -1 / s.v ** 2, 2 / s.v ** 3)
    def sqrt(s): r = np.sqrt(s.v); return s.fun(r, .5 / r, -.25 / r ** 3)


def geom(X, c):
    x = J(X[:, 0], gx=1.); y = J(X[:, 1], gy=1.); dx = x - c[0]; dy = y - c[1]; r = (dx * dx + dy * dy).sqrt()
    d1 = r - R; d0 = y; eta = d0 * (d0 + d1).inv(); return x, y, d0, d1, eta


def lift(X, c, U):
    """stream functions: for the disc moving with U, and for a unit level of the disc; cubic in eta with value and slope at both walls"""
    x, y, d0, d1, eta = geom(X, c); h01 = eta * eta * (3 - 2 * eta); h11 = eta * eta * (eta - 1)
    psd = U[0] * (y - c[1]) - U[1] * (x - c[0])                                   # rigid stream function of the disc
    G = d1.gx * psd.gx + d1.gy * psd.gy                                            # grad d1 . grad psd (psd is linear: its gradient is constant)
    Gj = J(G, U[1] * (-1) * d1.xx + U[0] * d1.xy, -U[1] * d1.xy + U[0] * d1.yy)    # first derivatives of G; second ones below
    # G = -U1 * d1_x + U0 * d1_y ; take it as a field by differencing the jet of d1 once more is not available: use closed forms
    dxv = X[:, 0] - c[0]; dyv = X[:, 1] - c[1]; rr = np.sqrt(dxv ** 2 + dyv ** 2)
    # d1_x = dx/r, d1_y = dy/r  ->  G = (-U1 dx + U0 dy) / r
    num = J(-U[1] * dxv + U[0] * dyv, gx=-U[1], gy=U[0]); rj = (J(dxv, gx=1.) * J(dxv, gx=1.) + J(dyv, gy=1.) * J(dyv, gy=1.)).sqrt(); Gf = num * rj.inv()
    ps = (psd - d1 * Gf) * h01 - (d0 + d1) * Gf * h11
    return ps, h01


def uG(ps):
    g = np.stack([ps.gx, ps.gy], -1); H = np.stack([np.stack([ps.xx, ps.xy], -1), np.stack([ps.xy, ps.yy], -1)], -2); return kx.curl_parts(g, H)


def mask(X, c, hard=False):
    x, y, d0, d1, eta = geom(X, c); t = (d0 + d1) * (1 / GM) - 1.; tv = np.clip(t.v, 0., 1.)
    if hard: return (t.v > .5) * 1., np.zeros((len(X), 2))
    inside = (t.v > 0) & (t.v < 1); f = tv * tv * (3 - 2 * tv); f1 = np.where(inside, 6 * tv * (1 - tv), 0.)
    return f, np.stack([f1 * t.gx, f1 * t.gy], -1)


def local_Q(X, c, x0, y0, h, i, j, n, masked, hard=False, bynode=False):
    """lattice Q2 times the disc's weight (times the mask): 18 vector functions of the cell; box walls by dropped nodes"""
    t = (X[:, 0] - x0) / h; r = (X[:, 1] - y0) / h
    L = lambda t: (np.stack([2 * (t - .5) * (t - 1), -4 * t * (t - 1), 2 * t * (t - .5)], 1), np.stack([4 * t - 3, -8 * t + 4, 4 * t - 1], 1) / h)
    a, da = L(t); b, db = L(r); w, gw, _ = kx.weight(X, c)
    if masked:
        m, gm = mask(X, c, hard); gw = gw * m[:, None] + w[:, None] * gm; w = w * m
    N = (a[:, :, None] * b[:, None, :]).reshape(len(X), 9); Nx = (da[:, :, None] * b[:, None, :]).reshape(len(X), 9); Ny = (a[:, :, None] * db[:, None, :]).reshape(len(X), 9)
    if bynode:
        xn = np.array([[x0 + a_ * h / 2, y0 + b_ * h / 2] for a_ in range(3) for b_ in range(3)]); kn = (xn[:, 1] + np.maximum(np.sqrt(((xn - c) ** 2).sum(1)) - R, 0.)) / GM - 1. > .5
        N = N * kn; Nx = Nx * kn; Ny = Ny * kn
    f = w[:, None] * N; gf = np.stack([gw[:, 0, None] * N + w[:, None] * Nx, gw[:, 1, None] * N + w[:, None] * Ny], -1)
    Ub = np.zeros((len(X), 18, 2)); Gb = np.zeros((len(X), 18, 2, 2))
    for k in range(2): Ub[:, k::2, k] = f; Gb[:, k::2, k, :] = gf
    I = (2 * i + np.arange(3))[:, None] + 0 * np.arange(3)[None, :]; Jn = 0 * np.arange(3)[:, None] + (2 * j + np.arange(3))[None, :]
    ok = (I > 0) & (I < 2 * n) & (Jn > 0) & (Jn < 2 * n); node = np.where(ok, I * (2 * n + 1) + Jn, -1).ravel()
    idx = np.where(np.repeat(node, 2) >= 0, 2 * np.repeat(node, 2) + np.tile([0, 1], 9), -1)
    return Ub, Gb, idx


def points(x0, x1, y0, y1, c, nx, ny):
    """wet points of a cell: columns in x (split at the disc's ends, its lowest point and its cuts with the cell), Gauss in y"""
    cx, cy = c; bp = [x0, x1]
    for v in (cx - R, cx + R, cx):
        if x0 < v < x1: bp.append(v)
    for yk in (y0, y1):
        d2 = R * R - (yk - cy) ** 2
        if d2 > 0:
            for v in (cx - math.sqrt(d2), cx + math.sqrt(d2)):
                if x0 < v < x1: bp.append(v)
    bp = sorted(bp); t, wt = kx.gauss01(nx); g = t * t * (3 - 2 * t); dg = 6 * t * (1 - t); ty, wy = kx.gauss01(ny); X = []; W = []
    for a, b in zip(bp[:-1], bp[1:]):
        x = a + (b - a) * g; wx = (b - a) * dg * wt; s2 = R * R - (x - cx) ** 2; blk = s2 > 0; s = np.sqrt(np.where(blk, s2, 0.))
        top = np.where(blk, np.minimum(y1, cy - s), y1); bot = np.where(blk, np.maximum(y0, cy + s), y1)
        for lo, ln in ((np.full_like(x, y0), top - y0), (bot, y1 - bot)):
            m = ln > 0
            if not m.any(): continue
            yy = lo[m, None] + ln[m, None] * ty[None, :]; ww = (wx[m] * ln[m])[:, None] * wy[None, :]
            X.append(np.stack([np.repeat(x[m], ny), yy.ravel()], 1)); W.append(ww.ravel())
    if not X: return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(X), np.concatenate(W)


def solve(arm, n, gap, U, q=0., nx=40, ny=10, spec=False):
    c = np.array([CX + q, R + gap]); h = LB / n; U = np.asarray(U, float)
    nl = 0 if arm == 'O' else ((n - 2) ** 2 if arm == 'B' else 2 * (2 * n + 1) ** 2); nd = nl + 1
    A = np.zeros((nd, nd)); b = np.zeros(nd); c0 = 0.; hrow = {}; hm = {}
    for i in range(n):
        for j in range(n):
            x0 = i * h; y0 = j * h; X, W = points(x0, x0 + h, y0, y0 + h, c, nx, ny)
            if not len(X): continue
            ps, lv = lift(X, c, U); uL, GL = uG(ps); uC, GC = uG(lv)
            if arm == 'O': Ub = np.zeros((len(X), 0, 2)); Gb = np.zeros((len(X), 0, 2, 2)); ix = np.zeros(0, int)
            else:
                Ub, Gb, idx = kx.local_B(X, c, x0, y0, h, i, j, n) if arm == 'B' else local_Q(X, c, x0, y0, h, i, j, n, arm in 'MY', arm == 'Y', arm == 'Z')
                k = idx >= 0; ix = idx[k]; Ub = Ub[:, k]; Gb = Gb[:, k]
                if arm in 'TMYZ':
                    dv = Gb[:, :, 0, 0] + Gb[:, :, 1, 1]; t = (X[:, 0] - x0) / h; r_ = (X[:, 1] - y0) / h
                    for a_ in (0, 1):
                        for b_ in (0, 1):
                            hat = (t if a_ else 1 - t) * (r_ if b_ else 1 - r_); key = (i + a_, j + b_)
                            if key not in hrow: hrow[key] = np.zeros(nd); hm[key] = 0.
                            hm[key] += (W * hat * hat) @ (mask(X, c, arm == 'Y')[0] ** 2 if arm in 'MY' else np.ones(len(X)))
                            hrow[key][ix] += (W * hat) @ dv
            Ub = np.concatenate([Ub, uC[:, None, :]], 1); Gb = np.concatenate([Gb, GC[:, None]], 1); ix = np.r_[ix, nd - 1]
            E = (Gb + Gb.swapaxes(-1, -2)) / 2; EL = (GL + GL.swapaxes(-1, -2)) / 2; WE = W[:, None, None, None] * E
            A[np.ix_(ix, ix)] += 2 * np.einsum('pakl,pbkl->ab', WE, E); b[ix] += 2 * np.einsum('pakl,pkl->a', WE, EL); c0 += W @ (EL ** 2).sum((1, 2))
    al = np.flatnonzero(np.diag(A) > 0); D = 1 / np.sqrt(np.diag(A)[al]); As = A[np.ix_(al, al)] * D[:, None] * D[None, :]; bs = b[al] * D; info = dict(alive=int(len(al)))
    rows = [r for r in (hrow[k_] for k_ in sorted(hrow)) if np.abs(r[al]).max() > 0]
    if spec:
        ks = [k_ for k_ in sorted(hrow) if np.abs(hrow[k_][al]).max() > 0]; la = al[al < nl]; Bm = np.array([hrow[k_][la] for k_ in ks]) / np.sqrt(np.array([hm[k_] for k_ in ks]))[:, None]
        Sc = Bm @ np.linalg.solve(A[np.ix_(la, la)] / 2, Bm.T); e = np.linalg.eigvalsh((Sc + Sc.T) / 2); e = e / 1.
        return dict(arm=arm, n=n, gap=gap, rows=len(ks), low=e[:5].tolist(), top=float(e[-1]))
    if rows:
        B = np.array(rows)[:, al] * D[None, :]; B /= np.linalg.norm(B, axis=1)[:, None]; _, s, Vt = np.linalg.svd(B, full_matrices=True)
        rk = int((s > 1e-6 * s[0]).sum()); Z = Vt[rk:].T; info.update(rows=len(rows), rank=rk)
    else:
        Z = np.eye(len(al)); info.update(rows=0, rank=0)
    Rm = Z.T @ As @ Z; ev, V = np.linalg.eigh(Rm); keep = ev > 1e-12 * ev[-1]; y = -V[:, keep] @ ((V[:, keep].T @ (Z.T @ bs)) / ev[keep]); cf = np.zeros(nd); cf[al] = D * (Z @ y)
    S = cf @ A @ cf + 2 * b @ cf + 2 * c0                                              # dissipation = force x speed
    return dict(arm=arm, n=n, gap=gap, q=float(q), S=float(S), level=float(cf[-1]), dropped=int((~keep).sum()), **info)


def films(out, n):
    res = []
    for name, U, th in (('push', (0., -1.), lambda g: 3 * math.sqrt(2) * math.pi * (R / g) ** 1.5), ('slide', (1., 0.), lambda g: 2 * math.sqrt(2) * math.pi * (R / g) ** .5)):
        for gap in (.3, .1, .03, .01, .003, .001):
            row = dict(move=name, gap=gap, theory=th(gap))
            for arm in 'OBTM':
                r = solve(arm, n, gap, U); row[arm] = r
            res.append(row); print(name, 'gap %g film theory %.5g |' % (gap, row['theory']), ' '.join('%s %.5g (%.3f of B)' % (a, row[a]['S'], row[a]['S'] / row['B']['S']) for a in 'OBTM'), '| B over theory %.3f' % (row['B']['S'] / row['theory']), flush=True)
    json.dump(res, open(out, 'w'))


def cross(out, n, arms='MYT'):
    """disc slid along the floor at gap 0.1 through one cell: steps of S where the count of living functions or rows changes"""
    res = []
    for arm in arms:
        key = lambda r: (r['alive'], r['rows']); qs = np.linspace(0.013, 0.987, 61); rec = [solve(arm, n, .1, (1., 0.), q) for q in qs]; ev = []
        for a, b_ in zip(rec[:-1], rec[1:]):
            if key(a) != key(b_):
                lo, hi = a, b_
                for _ in range(16):
                    md = solve(arm, n, .1, (1., 0.), (lo['q'] + hi['q']) / 2)
                    if key(md) == key(lo): lo = md
                    else: hi = md
                ev.append((lo['q'] + hi['q']) / 2)
        for q0 in ev:
            o = dict(arm=arm, q=q0)
            for e in (1e-4, 1e-5):
                Rr = {x: solve(arm, n, .1, (1., 0.), q0 + x) for x in (-3 * e, -e, e, 3 * e)}; sl = ((Rr[-e]['S'] - Rr[-3 * e]['S']) + (Rr[3 * e]['S'] - Rr[e]['S'])) / (4 * e)
                o['s%d' % round(-math.log10(e))] = (Rr[e]['S'] - Rr[-e]['S'] - sl * 2 * e) / abs(Rr[-e]['S']); o['count'] = [key(Rr[-e]), key(Rr[e])]
            res.append(o); print(arm, 'q %.6f count %s -> %s step at 1e-4: %.2e at 1e-5: %.2e' % (q0, *o['count'], o['s4'], o['s5']), flush=True)
        S = np.array([r['S'] for r in rec]); print(arm, 'events', len(ev), 'S over the cell: mean %.5g spread %.3e' % (S.mean(), (S.max() - S.min()) / S.mean()), flush=True)
    json.dump(res, open(out, 'w'))


def cross2(out, n, arm, nx='40'):
    """as cross, with four window sizes and a chosen number of points"""
    nx = int(nx); key = lambda r: (r['alive'], r['rows']); sv = lambda q: solve(arm, n, .1, (1., 0.), q, nx=nx); qs = np.linspace(0.013, 0.987, 41); rec = [sv(q) for q in qs]; res = []
    for a, b_ in zip(rec[:-1], rec[1:]):
        if key(a) != key(b_):
            lo, hi = a, b_
            for _ in range(18):
                md = sv((lo['q'] + hi['q']) / 2)
                if key(md) == key(lo): lo = md
                else: hi = md
            q0 = (lo['q'] + hi['q']) / 2; o = dict(arm=arm, q=q0, count=[key(lo), key(hi)]); st = []
            for e in (1e-3, 1e-4, 1e-5, 1e-6):
                Rr = {x: sv(q0 + x) for x in (-3 * e, -e, e, 3 * e)}; sl = ((Rr[-e]['S'] - Rr[-3 * e]['S']) + (Rr[3 * e]['S'] - Rr[e]['S'])) / (4 * e); st.append((Rr[e]['S'] - Rr[-e]['S'] - sl * 2 * e) / abs(Rr[-e]['S']))
            o['steps'] = st; res.append(o); print(arm, 'points', nx, 'q %.7f count %s -> %s steps at 1e-3 .. 1e-6:' % (q0, *o['count']), ' '.join('%.2e' % v for v in st), flush=True)
    json.dump(res, open(out, 'w'))


def spec(out, n):
    """values of rows x (viscous matrix)^-1 x rows', each row scaled by its own mass where the lattice part lives: smallest five and largest"""
    res = []
    for gap in (.3, .1, .01, .001):
        for arm in 'TM':
            r = solve(arm, n, gap, (0., -1.), spec=True); res.append(r); print(arm, 'cells', n, 'gap %g rows %d lowest' % (gap, r['rows']), ' '.join('%.2e' % v for v in r['low']), 'top %.3g' % r['top'], flush=True)
    json.dump(res, open(out, 'w'))


if __name__ == '__main__':
    a = sys.argv; dict(films=films, cross=cross, spec=spec, cross2=cross2)[a[1]](a[2], int(a[3]), *a[4:])
