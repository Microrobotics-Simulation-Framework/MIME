"""mtri.py: bodies with their own grid of split triangles inside the many-body program (multi.py): told motion with inertia. The step, the weights, the room and the solver are multi.py's; only the body's table and its sums are new."""
import sys, json, os, time, resource, numpy as np, multi as m
from multi import Many, Disc, GX, Re, rot, march2, fade
from types import SimpleNamespace as NS
from taylor import T
from shapes import Star
from tri import Tri, lay, mono, pieces, rest
def txy(x, y):
    n = len(x); k = np.result_type(x, y); a = np.zeros((10, n), k); b = np.zeros((10, n), k); a[0] = x; a[1] = 1; b[0] = y; b[2] = 1; return T(a), T(b)
class TriB:
    """outline P (counter-clockwise, about the body's own centre), layer L, fade over its last B"""
    def __init__(s, P, L, B, hc=.004, h0=.25, gr=.6, lev=1.):
        P = np.array(P, float); s.P, s.L, s.B, s.R = P, L, B, 0.; q = np.roll(P, -1, 0); cr = P[:, 0] * q[:, 1] - P[:, 1] * q[:, 0]; s.area = cr.sum() / 2; s.gy2 = (cr * ((P * P).sum(1) + (P * q).sum(1) + (q * q).sum(1))).sum() / 12 / s.area
        s.z = Star.__new__(Star); s.z.P = P; s.z.true = False; D = lambda X: s.z.dist(*T.xy(X)).c[0]; k = 0 if lev > .4 else 1; s.t = Tri.__new__(Tri); s.t.__dict__.update(Tri.table(*lay(P, D, k, hc * lev * 2**k, h0 * lev * 2**k, gr * lev * 2**k, L * 1.04))); s.n = s.t.n; s.on = np.ones(s.n, bool); s.sb = np.array([0, L]); s.t.c = np.zeros(2); z = s.t.V[s.t.outer]; z = z[np.argsort(np.arctan2(z[:, 1], z[:, 0]))]; s.rim = z; e = np.roll(z, -1, 0) - z; f = np.roll(e, -1, 0); assert (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0] > -1e-12).all(), 'rim not convex'
        X, w = s.t.points(None, 5); I, V = s.t.funcs(X); s.alone = np.bincount(np.where(I >= 0, I, s.n).ravel(), ((V[1]**2 + V[2]**2) * w[:, None]).ravel(), s.n + 1)[:-1]
    def loc(s, c, x, y): C, S = np.cos(c[2]), np.sin(c[2]); return C * (x - c[0]) + S * (y - c[1]), -S * (x - c[0]) + C * (y - c[1]), C, S
    def lab(s, C, S, v, gu, gv, uu, uv, vv): return [v, C * gu - S * gv, S * gu + C * gv, C * C * uu - 2 * C * S * uv + S * S * vv, C * S * (uu - vv) + (C * C - S * S) * uv, S * S * uu + 2 * C * S * uv + C * C * vv]
    def dist(s, c, x, y): u, v, C, S = s.loc(c, x, y); return s.lab(C, S, *s.z.dist(*txy(u, v)).d2())
    def own(s, c, x, y):
        u, v, C, S = s.loc(c, x, y); b = s.t; Y = np.stack([Re(u), Re(v)], 1); t = b.find(Y); ok = t >= 0; t = np.where(ok, t, 0); h = b.h[t]; k = (b.bary(Y, t).argmin(1) + 1) % 3
        M = mono((u - b.cen[t, 0]) / h, (v - b.cen[t, 1]) / h); G = b.C[t, k]; V = np.einsum('dna,nab->dnb', M, G) / np.stack([h**0, h, h, h * h, h * h, h * h])[:, :, None]; V = np.pad(np.where(ok[:, None], V, 0), ((0, 0), (0, 0), (0, 4))); I = np.pad(b.I[t], ((0, 0), (0, 4)), constant_values=-1); V = np.where(I >= 0, V, 0)
        assert b.nt < s.n; s.lost = getattr(s, 'lost', 0) + (~ok).sum(); I = np.where(I >= 0, I, 0); I[:, 15] = t; return I, s.lab(C, S, *V)
    def slopes(s, c, x, y, D):                  # beside a side only, faded out towards its corners (multi.py's rule for boxes)
        u, v, C, S = s.loc(c, x, y); n = len(s.P); F = [[0 * u] * 6 for _ in range(3)]
        for i in range(n):
            p0 = s.P[i]; e = s.P[(i + 1) % n] - p0; l = np.hypot(*e); e = e / l; nn = np.array([e[1], -e[0]]); q = (u - p0[0]) * e[0] + (v - p0[1]) * e[1]; p = (u - p0[0]) * nn[0] + (v - p0[1]) * nn[1]; o = 1. * ((Re(p) > 0) & (Re(q) > 0) & (Re(q) < l)); g = np.where(Re(q) > l / 2, -1., 1.); W = m.TAP * l / 2; a, a1, a2 = fade(np.where(g > 0, q, l - q) / W); a, a1, a2 = o * (1 - a), -o * a1 * g / W, -o * a2 / W**2
            nx, ny = C * nn[0] - S * nn[1], S * nn[0] + C * nn[1]; J = s.lab(C, S, a, a1 * e[0], a1 * e[1], a2 * e[0]**2, a2 * e[0] * e[1], a2 * e[1]**2)
            for k, f in enumerate((ny, -nx, -(p0 @ nn))): F[k] = [r + f * z for r, z in zip(F[k], J)]
        return F
    def inside(s, c, X): u, v, _, _ = s.loc(c, X[:, 0], X[:, 1]); return s.z.inside(np.stack([u, v], 1))
class ManyT(Many):
    """sums over triangles only: the body's own pieces, then the room cells less its grid, all less the disc"""
    def points(s, C):
        C = np.asarray(C); tb = [i for i, b in enumerate(s.B) if isinstance(b, TriB)]; ds = [i for i in range(s.nbod) if i not in tb]; assert len(tb) == 1 and len(ds) <= 1; i = tb[0]; b = s.B[i]; o = None; H = s.H
        if ds: d, cd = s.B[ds[0]], C[ds[0]]; o = NS(c=cd[:2], R=d.R, L=d.L, nth=d.nt, ang=cd[2], knots=lambda: d.sb)
        b.t.c = C[i, :2]; b.t.Q = rot(C[i, 2]); x, w = b.t.points(o, s.ng, True, s.L); W, R = rest(s.L, H, b.rim @ rot(C[i, 2]).T + C[i, :2]); a = np.stack([H * W, H * (W + [1, 0]), H * (W + 1.), H * (W + [0, 1])], 1)
        near = np.zeros(len(W), bool) if o is None else np.hypot(*(a.mean(1) - o.c).T) < o.R + o.L + .75 * H; q = a[near]; R = np.concatenate([R, q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); y, v = pieces(R, o, s.ng) if len(R) else (x[:0], w[:0]); g, gw = GX[4]; u, z = [t.ravel() for t in np.meshgrid((g + 1) / 2, (g + 1) / 2)]; k = W[~near]
        X = np.stack([(H * (k[:, :1] + u)).ravel(), (H * (k[:, 1:] + z)).ravel()], 1); G = np.tile(np.outer(gw, gw).ravel() * H * H / 4, len(k)); s.npt = (len(w), len(v), len(G)); s.wet = w.sum() + v.sum() + G.sum(); return np.concatenate([x, y, X]), np.concatenate([w, v, G])
TRI = 1.2 * np.array([[np.cos(np.radians(z)), np.sin(np.radians(z))] for z in (0, 80, 200)])       # 80, 60, 40 degrees
def mid(P): Q = np.roll(P, -1, 0); k = P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]; return ((P + Q) * k[:, None]).sum(0) / (3 * k.sum())
TRI = TRI - mid(TRI)
BOX = np.array([[-1, -.8], [1, -.8], [1, .8], [-1, .8]])
def ramp(t, tr=.25): z = min(max(t / tr, 0.), 1.); return (tr * (z**3 - z**4 / 2) if t < tr else tr / 2 + t - tr), z * z * (3 - 2 * z)
def scene(name, o):
    f = lambda k, d: float(o.pop(k, d)); H = f('H', .5); lay_ = f('lay', 3 * H); B = f('B', min(2 * H, lay_)); L = (8, 6); own = lambda P: TriB(P, lay_, B, hc=f('hc', .004), h0=f('h0', .5), gr=f('gr', .6), lev=f('lev', H / .5)); T_ = 1.
    if name in ('glide-tri', 'glide-box'): bod = [own(TRI if name == 'glide-tri' else BOX)]; q0 = np.array([[3.65, 3.05, 0]]); way = np.array([[1., 0, 0]])
    elif name in ('spin-tri', 'spin-box'): bod = [own(TRI if name == 'spin-tri' else BOX)]; q0 = np.array([[4.15, 3.05, 0]]); way = np.array([[0, 0, 1.]])
    elif name == 'corner': R = .8; k = np.array([4.03, 2.27]); bod = [Disc(R, lay_, B, H, h0=.015, g=.4, lev=f('levd', H / .25)), own(BOX)]; q0 = np.array([[*(k + [f('q', -.4), 1.01 * R]), 0], [*(k - [1., .8]), 0]]); way = np.array([[1., 0, 0], [0, 0, 0]]); T_ = .9
    s = ManyT(L, H, bod, rho=float(o.pop('rho', 100)), rb=0., **{k: float(o.pop(k)) for k in ('tau', 'Lw') if k in o}, gs=int(o.pop('gs', 6)), gt=int(o.pop('gt', 6)), gr=int(o.pop('gq', 8))); s.ng = int(o.pop('ng', 5)); s.chi0 = float(o.pop('chi0', .4))
    return s, (lambda t: q0 + ramp(t)[0] * way), (lambda t: ramp(t)[1] * way), float(o.pop('T', T_))
if __name__ == '__main__':
    o = dict(v.split('=') for v in sys.argv[2:]); tag = '-'.join(sys.argv[1:]).replace('=', ''); dt = float(o.pop('dt', .05)); eps = float(o.pop('weak', 0)); m.SLOPE = int(o.pop('slope', 1)); s, pose, rate, Tn = scene(sys.argv[1], o); assert not o, o; os.makedirs('out', exist_ok=True); t0 = time.time(); R = []
    print('unknowns', s.N, 'own', [b.n for b in s.B], 'room', s.N - s.r0, flush=True)
    def say(r):
        R.append({k: np.asarray(v).tolist() for k, v in r.items()}); print('%.4f' % r['t'], 'shown %.4g asleep %.2g' % (max(r['shown']) / max(R[-2]['E'] if len(R) > 1 else np.inf, 1e-300), r['asleep']), 'F', ' '.join('%.5g' % v for v in r['F'].ravel()), '| E %.5g W %.3g D %.3g l1 %.1e l2 %.2g false %.1e book %.0e n %d +%d -%d pts %d wet %.10f lost %d %.0fs %.1fGB' % (*(r[k] for k in 'E W D loss1 loss2 false book n born dropped pts'.split()), s.wet, sum(getattr(b, 'lost', 0) for b in s.B), time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True); json.dump(R, open('out/%s.json' % tag, 'w'))
    march2(s, dt, Tn, pose, rate, say=say, wk=m.weak(s, eps) if eps else None, stop=lambda r: r['E'] > 1e4)
