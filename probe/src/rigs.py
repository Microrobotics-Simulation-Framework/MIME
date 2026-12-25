"""Random 3-D scenes: boxes and capsules (or balls) in a box, and a ball in a ball. Curved cuts by nested lines with exact chords."""
import itertools, numpy as np
from geom import Rig, G4, W4, G8, W8, GUARD
from boxrig import BoxRig
SEED = 904417
LO, HI = np.array([-5.6, -5.4, -5.7]), np.array([5.7, 5.6, 5.3])


class CapRig(BoxRig):
    """caps: (end, end, radius)"""
    def __init__(s, caps, boxes=(), lo=LO, hi=HI):
        super().__init__(list(boxes), 0, None, 1.0, lo, hi)
        s.caps = [(np.array(a, float), np.array(b, float), float(r)) for a, b, r in caps]; s.memo = {}

    def fields(s, X):
        w, gw, a, b = super().fields(X); ph = (1 / w - 1) / s.h; g = -gw / (s.h * w[:, None]**2)
        for p, q, r in s.caps:
            d = q - p; L = d @ d; t = np.clip((X - p) @ d / L, 0, 1) if L > 0 else np.zeros(len(X)); v = X - p - t[:, None] * d; n = np.linalg.norm(v, axis=1); e = np.maximum(n - r, GUARD); ph = ph + 1 / e; g = g - v / np.maximum(n, 1e-300)[:, None] / e[:, None]**2
        w = 1 / (1 + s.h * ph); return w, -s.h * w[:, None]**2 * g, a, b

    def chord(s, c, X, k):
        """lines through X along axis k: ends of the part inside capsule c (empty: lo > hi)"""
        p, q, r = c; out = []; o = [i for i in range(3) if i != k]
        for m in (p, q):
            D = r * r - ((X[:, o] - m[o])**2).sum(1); h = np.sqrt(np.maximum(D, 0)); out.append((np.where(D > 0, m[k] - h, np.inf), np.where(D > 0, m[k] + h, -np.inf)))
        d = q - p; L = np.linalg.norm(d)
        if L > 0:
            u = d / L; y = X - p; y = y.copy(); y[:, k] = 0; e = -u[k] * u; e[k] += 1; f = y - (y @ u)[:, None] * u; A = e @ e; B = f @ e; C = (f * f).sum(1) - r * r; y0 = y @ u
            if A > 1e-14: D = B * B - A * C; h = np.sqrt(np.maximum(D, 0)); a, b = np.where(D > 0, (-B - h) / A, np.inf), np.where(D > 0, (-B + h) / A, -np.inf)
            else: a, b = np.where(C < 0, -np.inf, np.inf), np.where(C < 0, np.inf, -np.inf)
            if abs(u[k]) > 1e-14: t0, t1 = (0 - y0) / u[k], (L - y0) / u[k]; a, b = np.maximum(a, np.minimum(t0, t1)), np.minimum(b, np.maximum(t0, t1))
            else: ok = (y0 >= 0) & (y0 <= L); a, b = np.where(ok, a, np.inf), np.where(ok, b, -np.inf)
            bad = a > b; out.append((np.where(bad, np.inf, p[k] + a), np.where(bad, -np.inf, p[k] + b)))
        return np.min([a for a, _ in out], 0), np.max([b for _, b in out], 0)

    def gaps(s, X, k, k0, k1, caps):
        """fluid intervals of each line in (k0, k1): list of (lo, hi) arrays"""
        iv = [(np.full(len(X), k0), np.full(len(X), k1))]
        for c in caps:
            a, b = s.chord(c, X, k); no = a > b; a, b = np.where(no, k1, a), np.where(no, k1, b); iv = [z for p, q in iv for z in ((p, np.minimum(q, a)), (np.maximum(p, b), q))]
        return iv

    def ranges(s, f, a, b, m=65):
        """intervals of (a, b) on which f > 0, by samples and bisection; f takes a list of values"""
        x = np.linspace(a, b, m); x[0] += 1e-13; x[-1] -= 1e-13; v = f(x); out = []; st = a if v[0] else None
        for i in np.flatnonzero(v[1:] != v[:-1]):
            p, q = x[i], x[i + 1]
            for _ in range(42):
                c = .5 * (p + q)
                if f(np.array([c]))[0] == v[i]: p = c
                else: q = c
            if v[i]: out.append((st, p)); st = None
            else: st = q
        if st is not None: out.append((st, b))
        return [(p, q) for p, q in out if q - p > 1e-9]

    def close(s, c, rad):
        o = []
        for p, q, r in s.caps:
            d = q - p; L = d @ d; t = np.clip((c - p) @ d / L, 0, 1) if L > 0 else 0.; e = np.linalg.norm(c - p - t * d) - r
            if e < -rad: return None
            if e < rad: o.append(((p, q, r), c - p - t * d))
        return o

    def vol_quad(s, x0, h):
        key = tuple(np.round(16 * np.asarray(x0)).astype(int).tolist()) + (h,)
        if key not in s.memo: s.memo[key] = s.vq(np.array(x0, float), h)
        return s.memo[key]

    def vq(s, x0, h):
        near = s.close(x0 + h / 2, h * np.sqrt(3) / 2)
        if near is None: return None
        if not near: return super().vol_quad(x0, h)
        caps = [c for c, _ in near]; k = int(np.argmax(abs(near[0][1]))); a, b = (k + 1) % 3, (k + 2) % 3; P, W = [], []
        for c in itertools.product(*s.pieces(x0, x0 + h, range(3))):
            if not s.wet(np.array([.5 * (p + q) for p, q in c])): continue
            (k0, k1), (a0, a1), (b0, b1) = c[k], c[a], c[b]
            def X(av, bv): x = np.zeros((len(av), 3)); x[:, a] = av; x[:, b] = bv; return x
            wet = lambda av, bv: np.max([q - p for p, q in s.gaps(X(av, bv), k, k0, k1, caps)], 0) > 1e-10
            sa = np.linspace(a0, a1, 65); sa[0] += 1e-13; sa[-1] -= 1e-13; fb = lambda bs: np.array([wet(sa, np.full(65, v)).any() for v in bs])
            for p, q in s.ranges(fb, b0, b1, 33):
                for i in range(2):
                    for bv, wb in zip(p + (i + G4) * (q - p) / 2, W4 * (q - p) / 2):
                        for u, v in s.ranges(lambda av: wet(av, np.full(len(av), bv)), a0, a1):
                            for j in range(2):
                                av = u + (j + G4) * (v - u) / 2; wa = W4 * (v - u) / 2; x = X(av, np.full(4, bv))
                                for lo, hi in s.gaps(x, k, k0, k1, caps):
                                    ln = hi - lo; ok = ln > 1e-11
                                    if ok.any(): y = np.repeat(x[ok], 4, 0); y[:, k] = (lo[ok][:, None] + ln[ok][:, None] * G4).ravel(); P.append(y); W.append((wb * (wa * ln)[ok][:, None] * W4).ravel())
        return (np.concatenate(P), np.concatenate(W), True) if P else None

    def face_quad(s, x0, sd, d):
        E = (np.zeros((0, 3)), np.zeros(0)); y = np.array(x0, float); y[d] -= sd
        if s.vol_quad(x0, sd) is None or s.vol_quad(y, sd) is None: return E, E
        c = np.array(x0, float) + sd / 2; c[d] = x0[d]; near = s.close(c, sd * np.sqrt(2) / 2)
        if near is None: return E, E
        if not near: return super().face_quad(x0, sd, d)
        caps = [q for q, _ in near]; o = [i for i in range(3) if i != d]; v = near[0][1]; k, a = (o[0], o[1]) if abs(v[o[0]]) >= abs(v[o[1]]) else (o[1], o[0]); P, W = [], []
        for c in itertools.product(*s.pieces(np.array(x0, float), np.array(x0, float) + sd, (k, a))):
            m = np.zeros(3); m[d], m[k], m[a] = x0[d], .5 * sum(c[0]), .5 * sum(c[1])
            if not s.wet(m): continue
            def X(av): x = np.zeros((len(av), 3)); x[:, d] = x0[d]; x[:, a] = av; return x
            for p, q in s.ranges(lambda av: np.max([z - t for t, z in s.gaps(X(av), k, *c[0], caps)], 0) > 1e-10, *c[1]):
                for i in range(2):
                    x = X(p + (i + G8) * (q - p) / 2); wa = W8 * (q - p) / 2
                    for lo, hi in s.gaps(x, k, *c[0], caps):
                        ln = hi - lo; ok = ln > 1e-11
                        if ok.any(): z = np.repeat(x[ok], 8, 0); z[:, k] = (lo[ok][:, None] + ln[ok][:, None] * G8).ravel(); P.append(z); W.append(((wa * ln)[ok][:, None] * W8).ravel())
        return ((np.concatenate(P), np.concatenate(W)) if P else E), E


def dist(c, X):
    p, q, r = c; d = q - p; L = d @ d; t = np.clip((X - p) @ d / L, 0, 1) if L > 0 else np.zeros(len(X)); return np.linalg.norm(X - p - t[:, None] * d, axis=1) - r

def axis_perm(B, r):
    pm = r.permutation(3); return [(tuple(np.array(a)[pm]), tuple(np.array(b)[pm])) for a, b in B]

def move(rig, v):
    """the same scene with every body moved by v (the outer wall stays)"""
    v = np.array(v, float)
    if isinstance(rig, BoxRig):
        B = [(a + v, b + v) for a, b in rig.boxes]
        return CapRig([(a + v, b + v, r) for a, b, r in rig.caps], B) if isinstance(rig, CapRig) else BoxRig(B, 0, None, 1.0, LO, HI)
    rig.C0 = rig.C0 + v; return rig

def scene(fam, i):
    """-> rig, tile planes, H, words"""
    wide = None
    if fam == 'tw': fam, wide, i = 'throat', int(i) * 1e-7, 6       # the channel of throat:6 at another width, in units of 1e-7
    r = np.random.default_rng([SEED, sum(map(ord, fam)), int(i)]); u = r.uniform; F = 99.; pl = (-2, 2); un = lambda: (lambda d: d / np.linalg.norm(d))(r.standard_normal(3))
    lg = lambda a, b, n: 10**(np.log10(a) + (np.log10(b) - np.log10(a)) * (int(i) + u()) / n)     # one draw in each of n strata
    if fam == 'ball': g = lg(3, 3e-4, 10); return Rig(u(-.5, .5, 3), un(), 4 - g, h=1.0, L=0), (-3, 3), 5, 'gap %.2e' % g
    if fam == 'caps':
        R, L = u(.6, 1.8), u(1, 5); d = un(); c = u(-1, 1, 3); p, q = c - d * L / 2, c + d * L / 2; w = np.array([min(p[j], q[j]) - R - LO[j] for j in range(3)] + [HI[j] - max(p[j], q[j]) - R for j in range(3)]); g = lg(1, 1e-4, 10); j = int(np.argmin(w)); m = np.zeros(3); m[j % 3] = (g - w[j]) * (1 if j < 3 else -1)
        return CapRig([(p + m, q + m, R)]), pl, 4, 'r %.2f L %.2f wall gap %.2e' % (R, L, g)
    if fam == 'box': c, a = u(-1, 1, 3), u(.4, 2.4, 3); return BoxRig([(c - a, c + a)], 0, None, 1.0, LO, HI), pl, 4, 'half %.2f %.2f %.2f' % tuple(a)
    if fam == 'plate': t = lg(.5, .03, 6); c, a = u(-2, 2, 3), np.array([t / 2, u(1.5, 3.2), u(1.5, 3.2)]); pm = r.permutation(3); return BoxRig([((c - a)[pm], (c + a)[pm])], 0, None, 1.0, LO, HI), pl, 4, 'thickness %.2e' % t
    if fam == 'two':
        g = lg(.3, 1e-5, 8)
        if int(i) % 2: a, b = u(.6, 2, 3), u(.6, 2, 3); c = u(-.8, .8, 3); c2 = c + u(-.8, .8, 3); c2[0] = c[0] + a[0] + b[0] + g; m = np.array([-(c[0] + c2[0]) / 2 + u(-.4, .4), 0, 0]); return BoxRig(axis_perm([(c + m - a, c + m + a), (c2 + m - b, c2 + m + b)], r), 0, None, 1.0, LO, HI), pl, 4, 'two boxes, gap %.2e' % g
        R0, R1, L = u(1, 1.7), u(.6, 1.3), u(.5, 3); d, e = un(), un(); e -= d * (d @ e); e /= np.linalg.norm(e); c = u(-.4, .4, 3); s_ = u(-L / 2, L / 2); z = c + d * (R1 + g); p, q = z - e * (L / 2 + s_), z + e * (L / 2 - s_); return CapRig([(c - d * R0, c - d * R0, R0), (p, q, R1)]), pl, 4, 'ball and capsule, gap %.2e' % g
    if fam == 'throat':
        l = lg(.3, 1e-6, 10); l = wide or l; x = 0. if int(i) % 2 else float(r.choice(pl)); x += u(-.3, .3); T = u(.4, 1.2); a, b = x - T, x + T; y, z = u(-3, 3, 2); B = [((a, -F, -F), (b, y, F)), ((a, y + l, -F), (b, F, F)), ((a, y, -F), (b, y + l, z)), ((a, y, z + l), (b, y + l, F))]
        return BoxRig(axis_perm(B, r), 0, None, 1.0, LO, HI), pl, 4, 'width %.2e, %s a tile face' % (l, 'away from' if int(i) % 2 else 'across')
    if fam == 'layer':
        e = lg(.1, 1e-8, 10); t = 1. if int(i) % 2 else 2.; a = np.array([u(-3.8, -1.5), u(-3.8, -1.5), t - u(1.3, 3)]); b = np.array([u(1.5, 3.8), u(1.5, 3.8), t - e])
        if r.integers(2): a, b = np.r_[a[:2], -b[2]], np.r_[b[:2], -a[2]]
        return BoxRig(axis_perm([(a, b)], r), 0, None, 1.0, LO, HI), pl, 4, 'height %.2e, %s a tile face' % (e, 'away from' if int(i) % 2 else 'against')
    raise KeyError(fam)
