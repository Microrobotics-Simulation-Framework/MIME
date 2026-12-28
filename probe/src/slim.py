"""Least-energy stream function: lifts by shares of smooth distances + lattice splines times a few shapes, any number of lattices. Several function lists from one matrix."""
import json, math, sys, time, warnings
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
warnings.filterwarnings('ignore')
import scene, zl, lay, os
from jets import J, xy, d_smooth, D6, spl, lift, facint
REF = {(k, g): np.array(R) for k, g, R in json.load(open('ref.json'))}
def dist(q, X, Y):
    if len(q) != 192: return d_smooth(q, X, Y)
    c = q.mean(0); r = math.sqrt(((q - c)**2).sum(1).mean()) * math.cos(math.pi / 192); return ((X - c[0]) * (X - c[0]) + (Y - c[1]) * (Y - c[1])).pw(.5) - r   # a disc
def cub(q): return q * q * (3 - 2 * q)
def facing(P, X, Y):
    """Weight of a closed curve: 2/pi x integral of (cosine of the facing angle)^2 / r^2 over the part that faces the point."""
    r = J(np.zeros_like(X.c), 3); A = .5 * sum(P[i, 0] * P[(i + 1) % len(P), 1] - P[(i + 1) % len(P), 0] * P[i, 1] for i in range(len(P))); sg = -np.sign(A) if FAC['in'] == 0 else np.sign(A)
    at = lambda u: u.f([np.arctan(u.v), 1 / (1 + u.v**2), -2 * u.v / (1 + u.v**2)**2, (6 * u.v**2 - 2) / (1 + u.v**2)**3])
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(b - a)); t = (b - a) / L; h = ((X - a[0]) * (-t[1]) + (Y - a[1]) * t[0]) * sg; m = h.v > 0
        if not m.any(): continue
        h = h.sel(m); p = ((X - a[0]) * t[0] + (Y - a[1]) * t[1]).sel(m); hi = h.pw(-1.); u, v = p * hi, (p - L) * hi; F = lambda u: u * (1 + u * u).pw(-1.) + at(u)
        r.c[:, m] += ((F(u) - F(v)) * hi * (1 / math.pi)).c
    return r
FAC = {'on': int(__import__('os').environ.get('FACE', 0)), 'in': 0}
PAIR = os.environ.get('PAIR', '')
LAY = []                                                                       # lengths of the wall sets
QK = dict(c=float(os.environ.get('WC', 1)), k=float(os.environ.get('WK', 2)))
def shapes(P, X, Y, D, V, hs, need):
    a = []
    if FAC['on']:
        d = []
        for i, q in enumerate(P): FAC['in'] = int(i == 0); z = facing(q, X, Y); z.c[0] += 1e-9; d.append(z.pw(-1.))
    else: d = [dist(q, X, Y) for q in P]
    for q in d: z = 1 - q * (1 / D); z = J(z.c * (z.v > 0), 3); a.append(z * z * q.pw(-1.))
    S = a[0]
    for q in a[1:]: S = S + q
    Si = (S + 1 / D).pw(-1.); s = [(q * Si) for q in a]; H = [cub(q) for q in s]; T = H[0]
    for q in H[1:]: T = T + q
    chi = (1 - T) * (D if D > 60 else 1.); G = None
    for q in s: z = q * (1 - q); z = z * z; G = z if G is None else G + z
    W = None
    for q in d: z = q.pw(-1.); W = z if W is None else W + z
    W0 = W; W = W.pw(-1.); nx, ny = W.dx(), W.dy(); K = None                      # K: inverse gap between closed curves
    for i in range(len(d)):
        for k in range(i): z = d[i].pw(-1.) * d[k].pw(-1.) * W; K = z if K is None else K + z
    c = lambda q: q.cut(2); chi, G, K = c(chi), c(G), c(K); o = dict(c=chi, g=G, cx=chi * nx, cy=chi * ny, gx=G * nx, gy=G * ny); e = K * D * (K * D + 1).pw(-1.)
    o['k'] = G * e * (K * D); o['kx'], o['ky'] = o['k'] * nx, o['k'] * ny; o['w'] = c(W * W) * (1 / D**2 if D < 100 else 1.) * c((1 + W * W * (1 / D**2)).pw(-2.))
    for i, q in enumerate(s):                                                   # one shape a closed curve; one a pair of curves
        z = q * (1 - q); z = c(z * z); L = 'abcdefgh'[i]; o['b' + L] = z; o['s' + L] = z * c(q); o['t' + L] = z * c(q) * c(q); o['x' + L], o['y' + L], o['k' + L] = z * nx, z * ny, z * e * (K * D)
        for j in range(i): z = q * s[j]; o['p%s%s' % ('abcdefgh'[j], L)] = c(z * z)
    FS = {}                                                                     # diagnosis: a solid's functions kept apart by its faces (shares of the faces' own potentials)
    for i in range(len(P)):
        if not any(k[0] == 'L' and k[1] == 'abcdefgh'[i] for k in need) and not (i == 1 and any(k[0] == 'C' for k in need)): continue
        f = [facint(u, v, X, Y) for u, v in zip(P[i], np.roll(P[i], -1, 0))]; z = f[0]
        for q in f[1:]: z = z + q
        z = z.pw(-1.); FS[i] = [c(q * z) for q in f]
        if PAIR and len(f) == 4: g = FS[i]; FS[i] = [g[0] + g[1], g[2] + g[3]] if PAIR == 'A' else [g[0] + g[2], g[1] + g[3]]   # A parts opposite faces; B parts neighbours, keeps opposite faces together
    if len(P) == 2:
        for m_, f_ in enumerate(FS.get(1, [])):
            if 'C%d' % m_ in need: o['C%d' % m_] = chi * f_
    for i, q in enumerate(d):                                                   # wall sets: share cubed x profile of the wall's own distance
        L = 'abcdefgh'[i]
        if not any(k[0] in 'lL' and k[1] == L for k in need): continue
        e = (a[i] + 2 / D).pw(-1.)                                              # equals the distance near the wall, levels off at D/2
        for j, l in enumerate(LAY):
            for m_, f_ in enumerate(FS.get(i, [])):
                if 'L%s%d_%d' % (L, j, m_) in need: o['L%s%d_%d' % (L, j, m_)] = c(H[i]) * c(e.f(lay.prof(l)(e.v))) * f_
            if 'l%s%d' % (L, j) in need: o['l%s%d' % (L, j)] = c(H[i]) * c(e.f(lay.prof(l)(e.v)))
    for l, hl in enumerate(hs[1:], 1):                                          # finer lattices, windows fixed to the corners, radius 4 fine cells
        R = 4 * hl; r = None
        for v in V:
            q = 1 - ((X - v[0]) * (X - v[0]) + (Y - v[1]) * (Y - v[1])) * (1 / R**2); q = J(q.c * (q.v > 0), 3); q = 1 - q * q * q; r = q if r is None else r * q
        r = c(1 - r); o['c%d' % l] = chi * r; o['g%d' % l] = G * r
    return s, H, {k: v for k, v in o.items() if k in need}
def lifts(s, H, k, cen, X, Y, d=None):
    X = X.cut(2) - cen[0]; Y = Y.cut(2) - cen[1]; w = H[k].cut(2); return [w * p for p in (Y, -X, (X * X + Y * Y) * -.5)]
class Case:
    def __init__(s, kind, g, h, need, p=3, D=2., th=25., sh=(.37, .21), nq=9, small=.02, levels=0, abs_D=None, scn=None, slope=0, below=None):
        C, S, mv = scn or scene.scene(kind, g); P = [C] + list(S); t = math.radians(th); c, sn = math.cos(t), math.sin(t); sf = np.array(sh) * h; hs = [h / 2**l for l in range(levels + 1)]
        gap = {'far': .3, 'valve': g / 2, 'dam': g / 20}.get(kind, g); A, _ = zl.pieces([zl.rot(q, t, sf) for q in P], hs[-1] if levels > 1 else h, 1., small * min(gap, h)); A = lay.split(A, np.zeros(len(A)), lay.segs([zl.rot(q, t, sf) for q in P]), h, min(LAY), **QK)[0] if LAY else A; xl, yl, W, _ = zl.points(A, nq, 0., min(gap, h))
        x = c * (xl - sf[0]) - sn * (yl - sf[1]); y = sn * (xl - sf[0]) + c * (yl - sf[1]); V = np.concatenate(P); s.need = need; D = abs_D or D * h; s.nm = 3 * len(mv); s.npt = len(W)
        s.nL = s.nm + len(S); lo = [int(np.floor(min(xl.min(), yl.min()) / q)) - 1 for q in hs]; n1 = [int(np.floor(max(xl.max(), yl.max()) / q)) - l + 2 + p for q, l in zip(hs, lo)]
        s.off = {}; s.lat = {}; N = s.nL
        for f in need: l = int(f[1:]) if f[1:].isdigit() and f[0] in 'cg' else 0; s.off[f] = N; s.lat[f] = l; N += n1[l]**2
        K = 0; s.K2 = 0
        for u in range(0, len(x), 8000):
            q = slice(u, u + 8000); X, Y = xy(x[q], y[q]); sr, H, o = shapes(P, X, Y, D, V, hs, need); L = []; w = np.sqrt(W[q]); m = len(w)
            for b in mv: L += lifts(sr, H, b + 1, P[b + 1].mean(0), X, Y) if not slope else lift([d_smooth(z, X, Y) for z in P], sr, [z.cut(2) for z in H], b + 1, P[b + 1].mean(0), X, Y, 'pair')
            L += [z.cut(2) for z in H[1:]]; en = lambda F: np.concatenate([(F[5] - F[3]) * w, 2 * F[4] * w], -1)
            R = [np.arange(2 * m)] * s.nL; I = [np.full(2 * m, k) for k in range(s.nL)]; Q = [en(D6(z)) for z in L]
            for l, hl in enumerate(hs):
                fs = [f for f in need if s.lat[f] == l]
                if not fs: continue
                i, a0, a1, a2 = spl5(xl[q], hl, p); k, b0, b1, b2 = spl5(yl[q], hl, p); T = lambda a, b: (a[:, None] * b[None]).reshape((p + 1)**2, -1)
                v = T(a0, b0); e1 = T(a1, b0); e2 = T(a0, b1); ll = T(a2, b0); lm = T(a1, b1); mm = T(a0, b2)
                x1 = c * e1 - sn * e2; y1 = sn * e1 + c * e2; xx = c * c * ll - 2 * c * sn * lm + sn * sn * mm; yy = sn * sn * ll + 2 * c * sn * lm + c * c * mm; xyy = c * sn * (ll - mm) + (c * c - sn * sn) * lm
                idx = ((i - lo[l] + np.arange(p + 1)[:, None])[:, None] * n1[l] + (k - lo[l] + np.arange(p + 1)[:, None])[None]).reshape((p + 1)**2, -1)
                for f in fs:
                    z = o[f].c; dd = (2 * z[5] * v + 2 * z[2] * y1 + z[0] * yy) - (2 * z[3] * v + 2 * z[1] * x1 + z[0] * xx); of = 2 * (z[4] * v + z[1] * y1 + z[2] * x1 + z[0] * xyy); on = np.abs(z).max(0) > 0
                    B = np.concatenate([dd * w, of * w], 1); ii = np.tile(idx, (1, 2)) + s.off[f]; r = np.broadcast_to(np.arange(2 * m), ii.shape); on = np.tile(on, 2); R.append(r[:, on].ravel()); I.append(ii[:, on].ravel()); Q.append(B[:, on].ravel())
            F = sp.csr_matrix((np.concatenate(Q), (np.concatenate(R), np.concatenate(I))), (2 * m, N)); K = K + F.T @ F
            if below is not None: G2 = F[np.flatnonzero(np.tile(y[q] < below, 2))]; s.K2 = s.K2 + G2.T @ G2
        s.K2 = s.K2.tocsr() if below is not None else None; s.K = K.tocsr(); s.n1 = n1
    def solve(s, use, ridge=1e-13, sub=None):
        d = s.K.diagonal(); ok = np.zeros(len(d), bool); ok[:s.nL] = True
        for f in use: ok[s.off[f]:s.off[f] + s.n1[s.lat[f]]**2] = True
        i = np.flatnonzero(ok & (d > 1e-24 * d.max())); K = s.K[i][:, i].toarray(); q = 1 / np.sqrt(d[i]); K = K * q * q[:, None]; n = s.nm; A = K[n:, n:]; B = K[n:, :n]
        if sub is not None: M = sub[i][:, i].toarray() * q * q[:, None]
        s.last = A
        c = sl.cho_factor(A + ridge * np.eye(len(A)), check_finite=False); Yy = sl.cho_solve(c, B); R = K[:n, :n] - B.T @ Yy - Yy.T @ B + Yy.T @ (A @ Yy)
        if sub is not None: E = np.concatenate([np.eye(n), -Yy]); return R / q[:n] / q[:n][:, None], (E.T @ (M @ E)) / q[:n] / q[:n][:, None]
        return R / q[:n] / q[:n][:, None], len(A)
def spl5(x, h, p):
    if p in (2, 3): return spl(x, h, p)
    from scipy.interpolate import BSpline
    b = BSpline.basis_element(np.arange(p + 2.)); i = np.floor(x / h).astype(int); t = x / h - i; o = [[(b.derivative(k) if k else b)(t + p - j) / h**k for j in range(p + 1)] for k in range(3)]; return i, np.array(o[0]), np.array(o[1]), np.array(o[2])
def err(R, Q, kind):
    if kind in ('valve', 'dam'): E = np.zeros((6, 3)); E[:3] = np.eye(3); E[3:] = np.eye(3); E[1, 2], E[4, 2] = -.6, .6; R = E.T @ R @ E; Q = E.T @ Q @ E
    L = np.linalg.cholesky((Q + Q.T) / 2); M = np.linalg.solve(L, np.linalg.solve(L, R).T); e = np.linalg.eigvalsh((M + M.T) / 2) - 1; return [float('%.3g' % (100 * e[0])), float('%.3g' % (100 * e[-1]))]
SETS = {'S': 'c g', 'Q': 'c g gx gy k', 'c': 'c', '+gn': 'c g gx gy', '+cn': 'c g cx cy', '+k': 'c g k', '+w': 'c g w', '+n': 'c g cx cy gx gy', '+kn': 'c g k cx cy gx gy', 'all': 'c g k w cx cy gx gy kx ky', 'L1': 'c g c1 g1', 'L2': 'c g c1 g1 c2 g2', 'L3': 'c g c1 g1 c2 g2 c3 g3', 'L1g': 'c g g1', 'L2g': 'c g g1 g2'}
def names(q, nb):
    A = 'abcdefgh'[:nb]; o = []
    for f in SETS[q].split():
        if f == 'l*': o += ['l%s%d' % (a, j) for a in A for j in range(len(LAY))]; continue
        if f[-1] == '*': o += [f[0] + a for a in A] if f[0] != 'p' else ['p' + a + b for i, a in enumerate(A) for b in A[i + 1:]]
        else: o.append(f)
    return o
SETS.update({'Lay': 'c l*', 'LayB': 'c b* l*', 'Bs': 'c b* s*', 'Bsk': 'c b* s* k', 'Bt': 'c b* s* t*', 'Btk': 'c b* s* t* k', 'B': 'c b*', 'P': 'c p*', 'BP': 'c b* p*', 'Bn': 'c b* gx gy', 'Bcn': 'c b* cx cy', 'Bk': 'c b* k', 'Bnn': 'c b* x* y*', 'BQ': 'c b* gx gy k', 'BL1': 'c b* c1 g1', 'BL2': 'c b* c1 g1 c2 g2', 'Ball': 'c b* x* y* k* cx cy w'})
if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[2:]); out = open(sys.argv[1], 'a'); sets = kw['sets'].split(',')
    for kind in kw['kind'].split(','):
        for g in map(float, kw['g'].split(',')):
            if (kind, g) not in REF: continue
            need = []; nb = len(scene.scene(kind, g)[1]) + 1
            for q in sets: need += [f for f in names(q, nb) if f not in need]
            lev = max([int(f[1:]) for f in need if f[1:].isdigit()] + [0])
            for h in map(float, kw['h'].split(',')):
                for th, sx, sy in ((25., .37, .21), (0., .05, .62))[:int(kw.get('lat', 1))]:
                    t = time.time(); C = Case(kind, g, h, need, p=int(kw.get('p', 3)), D=float(kw.get('D', 2)), th=th, sh=(sx, sy), nq=int(kw.get('nq', 8)), small=float(kw.get('small', .1)), levels=lev, slope=int(kw.get('slope', 0)))
                    o = dict(kind=kind, g=g, h=h, th=th, p=int(kw.get('p', 3)), D=float(kw.get('D', 2)), nq=int(kw.get('nq', 8)), slope=int(kw.get('slope', 0)), face=FAC['on'], pts=C.npt, e={}, n={})
                    for q in sets:
                        try: R, n = C.solve(names(q, nb)); o['e'][q] = err(R, REF[kind, g], kind); o['n'][q] = n
                        except Exception as x: o['e'][q] = [repr(x)[:40]] * 2
                    o['t'] = round(time.time() - t); out.write(json.dumps(o) + '\n'); out.flush(); print(kind, g, h, th, C.npt, o['t'], o['e'], o['n'], flush=True)
