"""2-D: least energy, stream function = lifts by shares of smooth distances + ONE shape x lattice splines on nested cells, finer ones near the corners only.
win=1 smooth windows fixed to the corners; win=0 finer functions whose support lies in refined cells; win=2: the finer lattices are carried by the body and turn with it (windows as 1)."""
import json, math, sys, time, warnings
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
warnings.filterwarnings('ignore')
import scene, zl
from jets import J, xy, d_smooth, D6, lift
REF = {(k, g): np.array(R) for k, g, R in json.load(open('ref.json'))}
def cub(q): return q * q * (3 - 2 * q)
def spline(x, h, p):
    from scipy.interpolate import BSpline
    b = BSpline.basis_element(np.arange(p + 2.)); i = np.floor(x / h).astype(int); t = x / h - i; return i, *[np.array([(b.derivative(k) if k else b)(np.minimum(t + p - j, p + 1 - 1e-15)) / h**k for j in range(p + 1)]) for k in range(3)]
def factor(P, X, Y, D):
    """shares, lifts' weights, the open-water factor (D = 0: the smooth joint distance squared; else cut-off D)"""
    d = [d_smooth(q, X, Y) for q in P]; a = []
    for q in d:
        if D: z = 1 - q * (1 / D); z = J(z.c * (z.v > 0), 3); a.append(z * z * q.pw(-1.))
        else: a.append(q.pw(-1.))
    S = a[0]
    for q in a[1:]: S = S + q
    Si = (S + (1 / D if D else 0.)).pw(-1.); s = [q * Si for q in a]; H = [cub(q).cut(2) for q in s]
    if not D: return H, (Si * Si).cut(2)
    T = H[0]
    for q in H[1:]: T = T + q
    return H, 1 - T
def window(V, X, Y, R):
    r = None
    for v in V:
        t = ((X - v[0]) * (X - v[0]) + (Y - v[1]) * (Y - v[1])) * (1 / R**2); u = (1 - t) * (1 / .75); q = u.v; q = J(np.where(q >= 1, 0, np.where(q <= 0, 0, u.c)), 3); b = q * q * q * (10 + q * (-15 + 6 * q)); one = (t.v <= .25); b.c[:, one] = 0; b.c[0, one] = 1; b = 1 - b; r = b if r is None else r * b
    return (1 - r).cut(2)
class Case:
    def __init__(s, kind, g, h, L=0, win=1, p=2, D=0., th=25., sh=(.37, .21), nq=8, small=.1, rad=4., mass=0., scn=None):
        """D in cells (0: whole room)"""
        C, S, mv = scn or scene.scene(kind, g); P = [C] + list(S); t = math.radians(th); c, sn = math.cos(t), math.sin(t); sf = np.array(sh) * h; hs = [h / 2**l for l in range(L + 1)]; gap = {'far': .3, 'valve': g / 2, 'dam': g / 20}.get(kind, g); V = np.concatenate(P); Vl = np.array([zl.rot(V[i:i + 1], t, sf)[0] for i in range(len(V))]); PL = [zl.rot(q, t, sf) for q in P]; keep = []; reg = [None]
        def refined(ci, cj, l):                           # is this cell of level l split? (its corner of an ancestor's too)
            hl = hs[l]; r = np.full(ci.shape, 1e9)
            for v in Vl: r = np.minimum(r, np.hypot(np.maximum(np.maximum(ci * hl - v[0], v[0] - (ci + 1) * hl), 0), np.maximum(np.maximum(cj * hl - v[1], v[1] - (cj + 1) * hl), 0)))
            return r < rad * hs[l + 1]
        for l in range(L + 1):
            A, cell = zl.pieces(PL, hs[l], 1., small * min(gap, h)); ok = np.ones(len(A), bool); ci, cj = cell.T
            for k in range(l): ok &= refined(ci >> (l - k), cj >> (l - k), k)
            if l < L: ok &= ~refined(ci, cj, l)
            keep.append(A[ok])
        s.pc = len(np.concatenate(keep)); xl, yl, W, _ = zl.points(np.concatenate(keep), nq, 0., min(gap, h)); s.area = W.sum(); x = c * (xl - sf[0]) - sn * (yl - sf[1]); y = sn * (xl - sf[0]) + c * (yl - sf[1]); s.nm = 3 * len(mv); s.nL = s.nm + len(S); s.npt = len(W)
        lo = [int(np.floor(min(xl.min(), yl.min()) / q)) - 1 - p for q in hs]; n1 = [int(np.floor(max(xl.max(), yl.max()) / q)) - l + 3 for q, l in zip(hs, lo)]; off = s.nL + np.r_[0, np.cumsum([q * q for q in n1])]; N = off[-1]; K = 0; M0 = 0
        for u in range(0, len(x), 8000):
            q = slice(u, u + 8000); X, Y = xy(x[q], y[q]); H, chi = factor(P, X, Y, D * h); chi = chi.cut(2); w = np.sqrt(W[q]); m = len(w); LL = []
            for b in mv:
                X2 = X.cut(2) - P[b + 1].mean(0)[0]; Y2 = Y.cut(2) - P[b + 1].mean(0)[1]; LL += [H[b + 1] * z for z in (Y2, -X2, (X2 * X2 + Y2 * Y2) * -.5)]
            LL += H[1:]; en = lambda F: np.concatenate([(F[5] - F[3]) * w, 2 * F[4] * w] + ([F[1] * w * mass**.5, F[2] * w * mass**.5] if mass else []), -1); nr = 4 if mass else 2; R = [np.arange(nr * m)] * s.nL; I = [np.full(nr * m, k) for k in range(s.nL)]; Q = [en(D6(z)) for z in LL]
            for l in range(L + 1):
                z = chi * window(V, X, Y, rad * hs[l]) if l and win else chi; i, a0, a1, a2 = spline(xl[q], hs[l], p); k, b0, b1, b2 = spline(yl[q], hs[l], p); T = lambda a, b: (a[:, None] * b[None]).reshape((p + 1)**2, -1)
                v = T(a0, b0); e1 = T(a1, b0); e2 = T(a0, b1); ll = T(a2, b0); lm = T(a1, b1); mm = T(a0, b2); x1 = c * e1 - sn * e2; y1 = sn * e1 + c * e2; xx = c * c * ll - 2 * c * sn * lm + sn * sn * mm; yy = sn * sn * ll + 2 * c * sn * lm + c * c * mm; xyy = c * sn * (ll - mm) + (c * c - sn * sn) * lm
                idx = ((i - p - lo[l] + np.arange(p + 1)[:, None])[:, None] * n1[l] + (k - p - lo[l] + np.arange(p + 1)[:, None])[None]).reshape((p + 1)**2, -1); z = z.c; d6 = np.stack([z[0] * v, z[1] * v + z[0] * x1, z[2] * v + z[0] * y1, 2 * z[3] * v + 2 * z[1] * x1 + z[0] * xx, z[4] * v + z[1] * y1 + z[2] * x1 + z[0] * xyy, 2 * z[5] * v + 2 * z[2] * y1 + z[0] * yy]); B = en(d6); on = np.tile(np.abs(z).max(0) > 0, nr); ii = np.tile(idx, (1, nr)) + off[l]; r = np.broadcast_to(np.arange(nr * m), ii.shape); R.append(r[:, on].ravel()); I.append(ii[:, on].ravel()); Q.append(B[:, on].ravel())
            F = sp.csr_matrix((np.concatenate(Q), (np.concatenate(R), np.concatenate(I))), (nr * m, N)); K = K + F.T @ F
            if mass: F2 = F[2 * m:]; M0 = M0 + F2.T @ F2
        s.K = K.tocsr(); s.Ms = M0; s.ok = s.K.diagonal() > 0
        if L and not win:
            for l in range(1, L + 1):
                i, j = np.unravel_index(np.arange(n1[l]**2), (n1[l],) * 2); i = i + lo[l]; j = j + lo[l]; ok = np.ones(len(i), bool)
                for a in range(p + 1):
                    for b in range(p + 1):
                        for k in range(l): ok &= refined((i + a) >> (l - k), (j + b) >> (l - k), k)
                s.ok[off[l]:off[l + 1]] &= ok
        s.off = off
    def solve(s, ridge=1e-13):
        d = s.K.diagonal(); i = np.flatnonzero(s.ok & (d > 1e-24 * d.max())); K = s.K[i][:, i].toarray(); q = 1 / np.sqrt(d[i]); K = K * q * q[:, None]; n = s.nm; A = K[n:, n:]; B = K[n:, :n]; c = sl.cho_factor(A + ridge * np.eye(len(A)), check_finite=False); Y = sl.cho_solve(c, B); R = K[:n, :n] - B.T @ Y - Y.T @ B + Y.T @ (A @ Y); s.lv = [int(((i >= a) & (i < b)).sum()) for a, b in zip(s.off[:-1], s.off[1:])]; s.nnz = int(s.K[i][:, i].nnz); return R / q[:n] / q[:n][:, None], len(A)
def err(R, Q, kind):
    if kind in ('valve', 'dam'): E = np.zeros((6, 3)); E[:3] = np.eye(3); E[3:] = np.eye(3); E[1, 2], E[4, 2] = -.6, .6; R = E.T @ R @ E; Q = E.T @ Q @ E
    L = np.linalg.cholesky((Q + Q.T) / 2); M = np.linalg.solve(L, np.linalg.solve(L, R).T); e = np.linalg.eigvalsh((M + M.T) / 2) - 1; return [float('%.3g' % (100 * e[0])), float('%.3g' % (100 * e[-1]))]
PL = ((25., .37, .21), (0., .05, .62), (25., .11, .77), (45., .3, .9), (0., .5, .5), (10., .8, .4))
if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[2:]); out = open(sys.argv[1], 'a')
    for kind in kw['kind'].split(','):
        for g in map(float, kw['g'].split(',')):
            if (kind, g) not in REF: continue
            for h in map(float, kw['h'].split(',')):
                for L in map(int, kw['L'].split(',')):
                    for th, sx, sy in PL[:int(kw.get('lat', 1))]:
                        for win in map(int, kw.get('win', '1').split(',')):
                            if L == 0 and win == 0: continue
                            t = time.time(); C = Case(kind, g, h, L, win, p=int(kw.get('p', 2)), D=float(kw.get('D', 0)), th=th, sh=(sx, sy), nq=int(kw.get('nq', 8)), rad=float(kw.get('rad', 4)))
                            try: R, n = C.solve(); e = err(R, REF[kind, g], kind)
                            except Exception as x: e = repr(x)[:50]; n = 0
                            o = dict(kind=kind, g=g, h=h, L=L, win=win, p=int(kw.get('p', 2)), D=float(kw.get('D', 0)), th=th, rad=float(kw.get('rad', 4)), nq=int(kw.get('nq', 8)), n=n, lv=getattr(C, 'lv', []), nnz=getattr(C, 'nnz', 0), pts=C.npt, e=e, t=round(time.time() - t, 1)); out.write(json.dumps(o) + '\n'); out.flush(); print(o, flush=True)
