"""Round bodies in the coat code: a TAPERED CAPSULE (all balls with centres on a line, radii r1 to r2; r1 = r2: capsule; length 0: ball), rigidly placed.
Form: soft3.Model unchanged. A body gives: a rigid map (as a box does), its true distance with two slopes (`dist`), a plain grid on its bounding box. No line of the grid lies on the surface:
the stiffness jump is carried by what the form has already, c (second slope jumps at d = 0) and q ~ d^2 (outside only).
Points: own pieces in (place along the axis, angle, way from the axis), so that no piece crosses the surface; the body's own grid counts as a foreign one."""
import sys, numpy as np, scene3 as sc, soft3 as s3, lay
from soft3 import HI, uniq
_Body, _dist, _force, _place = s3.Body, lay.dist, sc.force, sc.place
def force(p, x):
    f = _force(p, x)
    if 'bend' in p: b = p['bend']; u = (x - np.array(p['c'])) @ np.array(b['e']); f = f + ((u * u - b['m']) * b['s'])[:, None] * np.array(b['dir'])
    return f
sc.force = force


class Round:
    def __init__(s, b, hb, near, w, cuts, fine=False):
        s.b, s.w, s.fine, s.bent, s.R = b, w, fine, False, 0; s.h, s.c, s.Q = np.array(b['half']), np.array(b['c']), np.array(b['Q']); s.r1, s.r2, s.L = b['round']; s.x1 = -s.h[0] + s.r1; s.x2 = s.x1 + s.L; s.sa = (s.r1 - s.r2) / s.L if s.L else 0.; s.ca = np.sqrt(1 - s.sa**2); s.kS, s.kT, s.ln = [], [], []; g = b.get('grade')
        for d in range(3):
            a = s.h[d] + w; m = int(np.ceil(2 * a / hb - 1e-6)); m += m % 2; e = np.linspace(-a, a, m + 1)
            if g and d:                            # thin places: lines by thirds towards the axis, down to the thinnest radius
                t = [hb]
                while t[-1] > 1.001 * g: t.append(max(t[-1] / 3, g))
                e = uniq(np.r_[e[np.abs(e) > 1.2 * hb], 0, t, [-v for v in t]])
            k = np.r_[[e[0]] * 4, e[1:-1], [e[-1]] * 4]; s.kS.append(k); s.kT.append(k); s.ln.append((e, e))
    def core(s, x):                                # jets of the distance to an inner ball of another stiffness, in the middle
        o = np.zeros((10, len(x))); y = x - s.c; q = np.maximum(np.sqrt((y * y).sum(1)), 1e-9); o[0] = q - s.b['core'][0]; o[1:4] = (y / q[:, None]).T
        for i in range(3):
            for j in range(i, 3): o[HI[i, j]] = ((i == j) - y[:, i] * y[:, j] / q**2) / q
        return o
    def inv(s, x): return (x - s.c) @ s.Q
    fwd = _Body.fwd
    def d2(s, X, r):                               # axis place, way from the axis -> distance (negative inside), its first slopes and the curvature along the profile
        t = (X - s.x1) * s.ca - r * s.sa; o = []
        for c, R in ((s.x1, s.r1), (s.x2, s.r2)): q = np.maximum(np.hypot(X - c, r), 1e-12); o.append((q - R, (X - c) / q, r / q, 1 / q))
        cone = ((X - s.x1) * s.sa + r * s.ca - s.r1, 0 * X + s.sa, 0 * X + s.ca, 0 * X); return [np.where(t <= 0, a, np.where(t >= s.L * s.ca, b, c)) for a, b, c in zip(o[0], o[1], cone)]
    def dist(s, x):
        y = (x - s.c) @ s.Q; r = np.maximum(np.hypot(y[:, 1], y[:, 2]), 1e-12); d, dx, dr, k = s.d2(y[:, 0], r); e = np.stack([0 * r, y[:, 1] / r, y[:, 2] / r], 1); ax = np.array([1., 0, 0]); g = dx[:, None] * ax + dr[:, None] * e; t = dr[:, None] * ax - dx[:, None] * e; f = np.cross(ax, e)
        H = k[:, None, None] * t[:, :, None] * t[:, None] + (dr / r)[:, None, None] * f[:, :, None] * f[:, None]; g = g @ s.Q.T; H = s.Q @ H @ s.Q.T; o = np.empty((10, len(x))); o[0] = d; o[1:4] = g.T
        for i in range(3):
            for j in range(i, 3): o[HI[i, j]] = H[:, i, j]
        return o
    # points: u = (1 + v: cap 1, cone, cap 2; angle about the axis; way from the axis, 1 at the surface, then in units of w)
    def own(s):
        n = max(1, int(np.ceil(s.L / .5))); a = [np.arange(0, 3) / 2] + ([1 + np.arange(1, n + 1) / n] if s.L else [[2.]]) + [[2.5, 3.]]; e = np.concatenate(a)
        return [e, np.linspace(-np.pi, np.pi, 9), np.array([0, s.b['core'][0] / s.r1 if s.b.get('core') else .5, 1, 1.15, 1.5, 2, 2.35])]
    def lay(s, u):
        v, p, t = u[..., 0], u[..., 1], u[..., 2]; f = v % 1; i = np.where(v <= 1, 0, np.where(v < 2, 1, 2)); a0 = np.arcsin(s.sa); th = np.where(i == 0, -np.pi / 2 + np.minimum(v, 1) * (a0 + np.pi / 2), np.where(i == 2, a0 + np.clip(v - 2, 0, 1) * (np.pi / 2 - a0), a0)); z = np.where(i == 0, 0, np.where(i == 2, 1, v - 1))
        R = s.r1 + z * (s.r2 - s.r1); way = np.where(t < 1, t * R, R + (t - 1) * s.w); return np.stack([s.x1 + z * s.L + way * np.sin(th), way * np.cos(th) * np.sin(p), way * np.cos(th) * np.cos(p)], -1), way, th, i, R
    def jac(s, u):                                 # volume of a unit of u, inside a piece (never on its border)
        X, way, th, i, R = s.lay(u); a0 = np.arcsin(s.sa); dw = np.where(u[..., 2] < 1, R, s.w); ro = way * np.cos(th); dth = np.where(i == 0, a0 + np.pi / 2, np.pi / 2 - a0)
        return dw * ro * np.where(i == 1, s.L * s.ca + 0 * way + np.where(i == 1, 0, 0), way * dth)


class Ring(Round):
    """torus: circle of radius R0 about its own third axis, tube radius r. The coat must end before the middle of the hole: 1.35 w < R0 - r"""
    def __init__(s, b, hb, near, w, cuts, fine=False): b = dict(b); s.R0, s.r = b['ring']; b['round'] = (s.r, s.r, 0); Round.__init__(s, b, hb, near, w, cuts, fine)
    def d2(s, X, r): q = np.maximum(np.hypot(X, r - s.R0), 1e-12); return [q - s.r, X / q, (r - s.R0) / q, 1 / q]
    def dist(s, x):
        P = np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]]); Q = s.Q; s.Q = Q @ P.T; o = Round.dist(s, x); s.Q = Q; return o      # Round's axis 1 = own axis 3
    def own(s): return [np.linspace(0, 2 * np.pi, 5), np.linspace(-np.pi, np.pi, 9), np.array([0, .5, 1, 1.15, 1.5, 2, 2.35])]
    def lay(s, u): t = u[..., 2]; way = np.where(t < 1, t * s.r, s.r + (t - 1) * s.w); ro = s.R0 + way * np.cos(u[..., 0]); return np.stack([ro * np.cos(u[..., 1]), ro * np.sin(u[..., 1]), way * np.sin(u[..., 0])], -1), way, ro
    def jac(s, u): _, way, ro = s.lay(u); return np.where(u[..., 2] < 1, s.r, s.w) * way * ro


def body(b, *a, **k): return (Ring if 'ring' in b else Round if 'round' in b else _Body)(b, *a, **k)
s3.Body = body
def dist(b, x):
    if not isinstance(b, Round): return _dist(b, x)
    y = b.inv(x); return np.maximum(b.d2(y[..., 2], np.hypot(y[..., 0], y[..., 1]))[0] if isinstance(b, Ring) else b.d2(y[..., 0], np.hypot(y[..., 1], y[..., 2]))[0], 0)
lay.dist = dist


class Model(lay.Model):
    def __init__(s, *a, **k):
        lay.Model.__init__(s, *a, **k); c = s.sc['bodies'][0].get('core')
        if c: s.mu = np.r_[s.mu, c[1]]
    def loads(s, x, lab, w):                       # 'x' loads: the core alone
        core = lab == len(s.bd) + 1; o = lay.Model.loads(s, x, 1 if core else lab, w)
        for j, n in enumerate(s.sc['loads']):
            if n[:5] == 'core_' and not core: o[j] = 0
        return o
    def lines(s, d, b): return b.own()[d] if isinstance(b, Round) else lay.Model.lines(s, d, b)
    def fields(s, x, W):
        D, H, V = lay.Model.fields(s, x, W)
        for k, b in enumerate(s.bd):
            if isinstance(b, Round): V[k] = 1 - lay.step((D[k] / s.w - 1) / .35, W['deg'])
        return D, H, V
    def args(s, x, own, D, H, V):
        A = lay.Model.args(s, x, own, D, H, V)
        if own and isinstance(s.bd[own - 1], Round): k = own - 1; X = s.knot(k, x, D[k]); live = (D[k] < s.w).reshape(len(x), -1).any(1)[:, None, None, None]; A += [np.where(live, X[..., i], 0) for i in range(3)] + [1 - np.exp(-D[k] / L) for L in s.lay]
        return A
    def cut(s, lo, hi, own, W):
        if not (own and isinstance(s.bd[own - 1], Round)): return lay.Model.cut(s, lo, hi, own, W)
        b = s.bd[own - 1]; sc.place = lambda q, X: _place(q, b.lay(X)[0])   # the rule asks for places through this one door
        try: return lay.Model.cut(s, lo, hi, own, W)
        finally: sc.place = _place
    def foreign(s, own, lo, hi, W):
        b = s.bd[own - 1] if own else None
        if not isinstance(b, Round): return lay.Model.foreign(s, own, lo, hi, W)
        sc.place = lambda q, X: _place(q, b.lay(X)[0])
        try: lay.Model.foreign(s, -own, lo, hi, W) if False else s._foreign(own, lo, hi, W)
        finally: sc.place = _place
    def _foreign(s, own, lo, hi, W):               # all bodies' grids, the body's own too: `own` hidden from the rule's "skip myself"
        keep = s.bd; m = own - 1; s.bd = [_Own(b, 1) if k == m else b for k, b in enumerate(keep)]
        try: lay.Model.foreign(s, Hid(own), lo, hi, W); key = [k for k in s.far if isinstance(k[1], Hid)]
        finally: s.bd = keep
        for k in key: s.far[k[0], own] = s.far.pop(k)
    def pieces(s, n, nr):
        for i, (x, w, lab) in enumerate(s._pieces(n, nr)): yield x, w, lab
    def _pieces(s, n, nr):
        W = s.way; mark = {}
        for own, (lo, hi, ch) in enumerate(s.layout()):
            b = s.bd[own - 1] if own else None; c = np.maximum(n - (ch < .3).astype(int) - (ch < .06), s.least); c = s.enough(c, n, own); k = c @ np.array([10000, 100, 1])
            for v in np.unique(k):
                q = np.flatnonzero(k == v); g = [s3.gauss(m) for m in c[q[0]]]; g3 = np.stack(np.meshgrid(*[a[0] for a in g], indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', *[a[1] for a in g]).ravel()
                for r in np.array_split(q, max(1, len(q) * len(w3) // 20000)):
                    l, h = lo[r][:, None], hi[r][:, None]; X = l + (h - l) * g3; w = np.prod(hi[r] - lo[r], 1)[:, None] * w3; lab = np.zeros(len(r), int)
                    if own and isinstance(b, Round): x = _place(b.b, b.lay(X)[0]); w = w * b.jac(X); t_ = (lo[r] + hi[r])[:, 2] / 2; lab = np.where(t_ < (b.b['core'][0] / b.r1 if b.b.get('core') else 0), len(s.bd) + 1, own * (t_ < 1))
                    elif own: x, *_, det, J, M = b.fwd(X.reshape(-1, 3)); x = x.reshape(X.shape); w = w * det.reshape(w.shape); lab = own * (np.abs((lo[r] + hi[r]) / 2) < b.h).all(1)
                    else: x = X
                    D, H, V = s.fields(x, W); S = H[own - 1] * V[own - 1] if own else 1 - sum(u * v for u, v in zip(H, V)); S = np.where(S < 1e-13, 0, S); yield x, w * S, lab
class Hid(int):
    """a body number that equals nothing in the rule's loop"""
    def __eq__(s, o): return isinstance(o, Hid) and int(s) == int(o)
    __hash__ = int.__hash__
def _Own(b, k): return b


# ---- scenes: name-ratio-r1-r2-L-tilt-al, e.g. round-100-1-1-0-0-0 (ball), round-100-.4-.1-3-.35-0 (tail)
def scene(name, grade=0, core=None):
    k, *a = name.split('-'); r, r1, r2, L, t, al = map(float, a); half = ((L + r1 + r2) / 2, max(r1, r2), max(r1, r2)) if k == 'round' else (r1 + r2, r1 + r2, r2); b = sc.box('rod', r, (3.87, 3, 3.06), half, sc.roty(t))   # ring-ratio-R0-r-0-tilt-al
    if k == 'ring': b['ring'] = (r1, r2)
    else: b['round'] = (r1, r2, L)
    if grade: b['grade'] = min(r1, r2)
    V = np.pi * (2 / 3 * (r1**3 + r2**3) if k == 'round' else 2 * np.pi * r1 * r2**2)
    if L: sa = (r1 - r2) / L; x1, x2 = r1 * sa, L + r2 * sa; q1, q2 = r1 * np.sqrt(1 - sa**2), r2 * np.sqrt(1 - sa**2); cap = lambda R, h: np.pi * h * h * (3 * R - h) / 3; V = np.pi / 3 * (x2 - x1) * (q1 * q1 + q1 * q2 + q2 * q2) + cap(r1, r1 + r1 * sa) + cap(r2, r2 - r2 * sa)
    bx = np.prod(2 * np.array(half)); part = lambda f0=(0, 0, 0), A=None: sc.part(b, np.array(f0) * bx / V, None if A is None else np.array(A) * bx / V); LO = {'push_x': [part((1, 0, 0))], 'push_y': [part((0, 1, 0))], 'push_z': [part((0, 0, 1))]}
    for n in ('spin_y', 'shear_xz', 'stretch_z', 'spin_z', 'shear_xy'): LO[n] = [part(A=sc.AS[n])]
    if L: p = part(); e = np.array(b['Q'])[:, 0]; p['bend'] = dict(e=e.tolist(), dir=np.array(b['Q'])[:, 2].tolist(), m=L * L / 12, s=12 / L**2 / V); LO['bend'] = [p]
    if core:
        b['core'] = core; g = (r1 / core[0])**3
        for n in ('push_x', 'push_z', 'spin_y', 'stretch_z'): LO['core_' + n] = [dict(p, f0=(np.array(p['f0']) * g).tolist(), A=(np.array(p['A']) * g).tolist()) for p in LO[n]]
    return dict(sc.fin(name, [b], LO, al), V=V)
