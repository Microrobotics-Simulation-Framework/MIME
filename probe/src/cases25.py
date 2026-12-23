"""cases25: the 2-D test set of the round, as data. numpy only. No reference value and no pass line is in this file.

UNITS. Lengths in cells of the h = 1 lattice; mu = 1. The geometry never changes with h: refining means h = 0.5 under the same shapes.
SIGNS (as the earlier set). Fluid stress s = -p I + 2 mu D(u), D = (grad u + grad u^T) / 2, also where div u != 0. F = int s n dS is the force BY THE FLUID ON
THE BODY, n out of the body; T = int (x - c) x (s n) dS about the body's centre c, counter-clockwise positive. A rigid body moves with U + Om x (x - c)
= (Ux - Om (y - cy), Uy + Om (x - cx)). Everything is reported in WORLD axes.
CURVES. Every surface is a CLOSED CURVE run with the SOLID ON ITS LEFT: a body counter-clockwise, the box of walls clockwise. So n = (ty, -tx) points into the
fluid everywhere, and the curvature is positive where the solid is convex. See class Curve.
LATTICE POSE (ox, oy, a): lines at X = h (i + ox) and Y = h (j + oy) under ALL the geometry, a in RADIANS:
x = X cos a - Y sin a, y = X sin a + Y cos a. Level k has its lines at h / 2^k from those.
EQUATIONS, field 'eq':  'stokes'  0 = div s, div u = q (q = 0 unless 'source' is given); no inertia, no transport.
  'linear'  rho du/dt = div s, div u = 0, geometry frozen at t = 0 (inertia, NO convective term, infinitesimal motion)
  'ns'      rho (du/dt + u . grad u) = div s, div u = 0 (inertia AND the convective term)
  'quasi'   'stokes' at every instant while the body moves (no inertia, no transport)
Soft bodies: density rho_s, no viscosity of their own; velocity and traction are continuous at the soft face.
  'linear': s = 2 G e(d) + lam tr e(d) I, plane strain, d the displacement.   'ns': W(F) = G/2 (|F|^2 - 2 - 2 ln J) + lam/2 (ln J)^2 per reference area, FINITE motion.
"""
import zlib
import numpy as np
R, MU = 6.0, 1.0
PUBLIC_SEED, PUBLIC_POSES = 2512, 6
_V = lambda *a: np.array(a, float)
_rot = lambda v, a: _V(v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a))

# ------------------------------------------------------------------ closed curves
class Curve:
    """A closed curve of n segments in local axes, placed by a centre c and an angle th. The parameter t runs over [0, n): segment int(t), fraction t - int(t).
    Segments: ('l', p, q) a line; ('a', centre, r, a0, a1) an arc of a circle; ('e', centre, A, B, t0, t1) an arc of an ellipse with half axes A, B on the
    local axes, x = (A cos, B sin). point, tangent (unit), normal (into the fluid), curvature, speed (|dx/dt|) are exact and take arrays of t. 'side' names
    the segments of a box. Smoothness: at every integer t the curvature may jump; at corners() the tangent does."""
    def __init__(s, segs, c=(0, 0), th=0.0, side=None): s.segs, s.c, s.th, s.side, s.n = list(segs), np.array(c, float), float(th), side, len(segs)
    def at(s, c, th): return Curve(s.segs, c, th, s.side)
    def world(s, X): X = np.asarray(X, float); k, m = np.cos(s.th), np.sin(s.th); return s.c + np.stack([k * X[..., 0] - m * X[..., 1], m * X[..., 0] + k * X[..., 1]], -1)
    def local(s, x): d = np.asarray(x, float) - s.c; k, m = np.cos(s.th), np.sin(s.th); return np.stack([k * d[..., 0] + m * d[..., 1], -m * d[..., 0] + k * d[..., 1]], -1)
    def _eval(s, t):
        """local point, first and second derivative in t"""
        t = np.atleast_1d(np.asarray(t, float)) % s.n; X, D, H = (np.zeros((len(t), 2)) for _ in range(3)); k = np.minimum(t.astype(int), s.n - 1)
        for i in np.unique(k):
            I = k == i; u = (t[I] - i)[:, None]; q = s.segs[i]
            if q[0] == 'l': p, e = np.array(q[1], float), np.array(q[2], float) - q[1]; X[I] = p + u * e; D[I] = e
            else:
                A, B = (q[2], q[2]) if q[0] == 'a' else q[2:4]; a0, a1 = q[-2:]; w = a1 - a0; f = a0 + w * u[:, 0]; co, si = np.cos(f), np.sin(f)
                X[I] = np.array(q[1]) + np.stack([A * co, B * si], -1); D[I] = w * np.stack([-A * si, B * co], -1); H[I] = -w * w * np.stack([A * co, B * si], -1)
        return X, D, H
    def point(s, t): return s.world(s._eval(t)[0])
    def speed(s, t): return np.hypot(*s._eval(t)[1].T)
    def tangent(s, t): D = s._eval(t)[1]; D = D / np.hypot(*D.T)[:, None]; k, m = np.cos(s.th), np.sin(s.th); return np.stack([k * D[:, 0] - m * D[:, 1], m * D[:, 0] + k * D[:, 1]], -1)
    def normal(s, t): T = s.tangent(t); return np.stack([T[:, 1], -T[:, 0]], -1)
    def curvature(s, t): _, D, H = s._eval(t); return (D[:, 0] * H[:, 1] - D[:, 1] * H[:, 0]) / np.hypot(*D.T) ** 3
    def corners(s):
        """[(t, turning angle)] where the tangent jumps; positive: a convex corner of the solid"""
        out = []
        for i in range(s.n):
            a, b = s.tangent(np.array([(i - 1e-9) % s.n, i + 0.0])); w = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
            if abs(w) > 1e-6: out.append((float(i), float(w)))
        return out
    def params(s, ds=0.05, least=8): return np.concatenate([i + np.arange(m) / m for i in range(s.n) for m in [max(1 if s.segs[i][0] == 'l' else least, int(np.ceil(s.speed(i + np.linspace(0, .999, 9)).max() / ds)))]])
    def polygon(s, ds=0.05): return s.point(s.params(ds))
    def is_polygon(s): return all(q[0] == 'l' for q in s.segs)
    def distance(s, x):
        """distance to the curve, without sign"""
        X = s.local(x); best = np.full(X.shape[:-1], np.inf)
        for q in s.segs:
            if q[0] == 'l':
                p, e = np.array(q[1], float), np.array(q[2], float) - q[1]; u = np.clip(((X - p) @ e) / (e @ e), 0, 1); w = X - p - u[..., None] * e; d = np.hypot(w[..., 0], w[..., 1])
            else:
                A, B = (q[2], q[2]) if q[0] == 'a' else q[2:4]; a0, a1 = q[-2:]; W = X - np.array(q[1]); f = np.linspace(a0, a1, 65); z = np.stack([A * np.cos(f), B * np.sin(f)], -1)
                g = f[np.argmin(((W[..., None, :] - z) ** 2).sum(-1), -1)]; lo, hi = min(a0, a1), max(a0, a1)
                if q[0] == 'a': m = .5 * (lo + hi); g = np.clip(m + (np.arctan2(W[..., 1], W[..., 0]) - m + np.pi) % (2 * np.pi) - np.pi, lo, hi)
                else:
                    for _ in range(30):
                        c, i = np.cos(g), np.sin(g); r0, r1 = A * c - W[..., 0], B * i - W[..., 1]; g1 = -A * i * r0 + B * c * r1; g2 = (A * i) ** 2 + (B * c) ** 2 - A * c * r0 - B * i * r1
                        g = np.clip(g - np.clip(g1 / np.where(g2 > 1e-12, g2, (A * i) ** 2 + (B * c) ** 2 + 1e-12), -.05, .05), lo, hi)
                d = np.hypot(W[..., 0] - A * np.cos(g), W[..., 1] - B * np.sin(g))
            best = np.minimum(best, d)
        return best
    def enclosed(s, x, ds=0.02):
        """True inside the closed curve (whichever way it runs), by crossings of a fine polygon"""
        x = np.asarray(x, float); p = s.point(s.params(ds, 256)); q = np.roll(p, -1, 0); sh = x.shape[:-1]; x = x.reshape(-1, 2); n = np.zeros(len(x), int)
        for k in range(0, len(x), 4000):
            X, Y = x[k:k + 4000, :1], x[k:k + 4000, 1:]; c = (p[:, 1] > Y) != (q[:, 1] > Y); e = q[:, 1] - p[:, 1]; n[k:k + 4000] = (c & (X < p[:, 0] + (Y - p[:, 1]) * (q[:, 0] - p[:, 0]) / np.where(e == 0, 1, e))).sum(1)
        return (n % 2 == 1).reshape(sh)
def disc(c, r): return Curve([('a', (0, 0), r, k * np.pi / 2, (k + 1) * np.pi / 2) for k in range(4)], c)
def ellipse(c, A, B, th=0.0): return Curve([('e', (0, 0), A, B, k * np.pi / 2, (k + 1) * np.pi / 2) for k in range(4)], c, th)
def polygon(P, c=(0, 0), th=0.0): return Curve([('l', tuple(P[i]), tuple(P[(i + 1) % len(P)])) for i in range(len(P))], c, th)
def rectangle(a, b, c=(0, 0), th=0.0): return polygon([(-a, -b), (a, -b), (a, b), (-a, b)], c, th)
def rounded(P, rad, c=(0, 0), th=0.0):
    """counter-clockwise polygon, each corner rounded by its radius"""
    P = np.array(P, float); n = len(P); arcs, ends = [], []
    for i in range(n):
        p, a, b, r = P[i], P[i - 1], P[(i + 1) % n], rad[i]; u = (p - a) / np.hypot(*(p - a)); v = (b - p) / np.hypot(*(b - p)); w = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v); o = np.sign(w)
        l = r * np.tan(abs(w) / 2); s, e = p - l * u, p + l * v; z = s + o * r * _V(-u[1], u[0]); a0 = np.arctan2(*(s - z)[::-1]); arcs.append(('a', tuple(z), r, a0, a0 + w)); ends.append((s, e))
    out = []
    for i in range(n):
        out.append(arcs[i]); p, q = ends[i][1], ends[(i + 1) % n][0]
        if np.hypot(*(q - p)) > 1e-9: out.append(('l', tuple(p), tuple(q)))
    return Curve(out, c, th)
def stadium(a, t, c=(0, 0), th=0.0): return Curve([('l', (-a, -t), (a, -t)), ('a', (a, 0), t, -np.pi / 2, np.pi / 2), ('l', (a, t), (-a, t)), ('a', (-a, 0), t, np.pi / 2, 1.5 * np.pi)], c, th)
def grooved(wide=2.5, narrow=0.5, c=(0, 0), th=0.0):
    """block 18 x 12, corners rounded 2; a groove 'wide' across from the top (centre line X = -3.5) and one 'narrow' across from the bottom (X = 4), both 7 deep,
    round bottoms, mouths rounded 0.5. With 2.5 and 0.5 this is the earlier set body. Across = local X, along = local Y; c is the block's centre."""
    w, m = wide / 2, narrow / 2
    return rounded([(-9, -6), (4 - m, -6), (4 - m, 1), (4 + m, 1), (4 + m, -6), (9, -6), (9, 6), (-3.5 + w, 6), (-3.5 + w, -1), (-3.5 - w, -1), (-3.5 - w, 6), (-9, 6)], [2, .5, m, m, .5, 2, 2, .5, w, w, .5, 2], c, th)
def slotted(c, th):
    """the earlier set slotted block: the 18 x 12 block with both grooves cut right through; three closed curves, one rigid piece"""
    return [rounded([(l, -6), (r, -6), (r, 6), (l, 6)], [a, b, b, a], c, th) for l, r, a, b in ((-9, -4.75, 2, .5), (-2.25, 3.75, .5, .5), (4.25, 9, .5, 2))]
def finned(n, r=4.0, half=0.3, height=2.0, lean=0.0, c=(0, 0), th=0.0):
    """a disc of radius r with n straight fins of half-thickness 'half'. Fin k's centre line leaves the disc at angle 2 pi k / n and is turned by 'lean' from the
    radius there; its round tip ends 'height' from that point. Roots are sharp (concave corners of the solid)."""
    segs, ends = [], []
    for k in range(n):
        f = 2 * np.pi * k / n; p = r * _V(np.cos(f), np.sin(f)); d = _V(np.cos(f + lean), np.sin(f + lean)); m = _V(-d[1], d[0]); foot = []
        for s in (-1, 1): q = p + s * half * m; b = q @ d; foot.append(q + (-b + np.sqrt(b * b - q @ q + r * r)) * d)
        z = p + (height - half) * d; a = f + lean; segs.append([('l', tuple(foot[0]), tuple(z - half * m)), ('a', tuple(z), half, a - np.pi / 2, a + np.pi / 2), ('l', tuple(z + half * m), tuple(foot[1]))]); ends.append([np.arctan2(*q[::-1]) for q in foot])
    out = []
    for k in range(n): a0, a1 = ends[k][1], ends[(k + 1) % n][0]; out += segs[k] + [('a', (0, 0), r, a0, a0 + (a1 - a0) % (2 * np.pi))]
    return Curve(out, c, th)

# ------------------------------------------------------------------ pieces and boxes
def box(x0, x1, y0, y1, velocity=(0., 0.), **opened):
    """the outer rectangle, run clockwise (solid outside). sides: 'v' = a wall with the given velocity (one piece, whatever is not open), 't' = open, traction given"""
    side = ["left", "top", "right", "bottom"]; return dict(kind="wall", rect=(x0, x1, y0, y1), curves=[Curve([('l', (x0, y0), (x0, y1)), ('l', (x0, y1), (x1, y1)), ('l', (x1, y1), (x1, y0)), ('l', (x1, y0), (x0, y0))], side=side)],
        sides={k: opened.get(k, 'v') for k in side}, velocity=tuple(velocity))
def rigid(curves, c=None): curves = curves if isinstance(curves, list) else [curves]; return dict(kind="rigid", curves=curves, c=np.array(curves[0].c if c is None else c, float))
def piece_sd(p, x):
    """signed distance to one piece, positive outside its solid"""
    d = np.min([c.distance(x) for c in p["curves"]], 0); i = np.any([c.enclosed(x) for c in p["curves"]], 0); return np.where(i == (p["kind"] == "wall"), d, -d)
def fluid_sd(case, x): return np.min([piece_sd(p, x) for p in [case["box"]] + case["bodies"]], 0)

# ------------------------------------------------------------------ poses
def poses(cid, seed=PUBLIC_SEED, n=PUBLIC_POSES):
    """n random poses of the case called cid: offsets uniform in the cell, angle uniform in 0 to 90 degrees (given in radians)"""
    r = np.random.default_rng([int(seed), zlib.crc32(cid.encode())]).random((n, 3)); return [(float(a), float(b), float(c * np.pi / 2)) for a, b, c in r]
def through(p, a, h=1.0, hf=None, across=0.37):
    """the pose that puts a lattice line of direction a (radians) through p: a line of level 0, or, with hf = h / 2^k, a line of level k that is of no coarser level"""
    y = -p[0] * np.sin(a) + p[1] * np.cos(a) - (hf if hf and hf < h else 0.0); oy = (y / h) % 1.0; q = int(np.floor(a / (np.pi / 2) + 1e-12)); a = a - q * np.pi / 2; o = (across, oy)
    for _ in range(q % 4): o = ((-o[1]) % 1.0, o[0])
    return (float(o[0]), float(o[1]), float(a))
def named_poses(case, h=1.0, hf=None):
    """{name: pose}. Without hf, the line named is one of level 0; with hf (your finest cell size in that run) one of that level. Run both."""
    return {k: through(p, a, h, hf) for k, (p, a) in case.get("named", {}).items()}

# ------------------------------------------------------------------ the cases: id -> dict
CASES = {}
_wallmotions = dict(slide={0: ((1, 0), 0)}, squeeze={0: ((0, 1), 0)}, rotate={0: ((0, 0), 1)})       # motion name -> {body: (U, Om)}; every body not named is held
_xy = lambda **k: dict(eq="stokes", motions=_wallmotions, axes=((1, 0), (0, 1)), report="F, T", **k)
_facing = lambda x, g: dict(mid=((x, g / 2), 0.0), wall=((x, 0.001), 0.0), face=((x, g - 0.001), 0.0))
# S1 films. A cylinder by the bottom wall of a closed box (the earlier set C1); a pair of radius 6 and 3
for g in (1.0, 0.1, 0.01, 0.001):
    CASES[f"S1.g{g}"] = dict(_xy(letter="S1"), box=box(-18, 18, 0, 24), bodies=[rigid(disc((0, R + g), R))], named=_facing(0, g) if g > .002 else dict(mid=((0, g / 2), 0.0)))
    if g == .001: CASES["S1.g0.001"]["read_only"] = True
_t = np.pi / 6; _e = ((np.cos(_t), np.sin(_t)), (-np.sin(_t), np.cos(_t)))
CASES["S1.pair"] = dict(letter="S1", eq="stokes", box=box(-24, 24, -20, 20), bodies=[rigid(disc(6.005 * _V(*_e[0]), 6.0)), rigid(disc(-3.005 * _V(*_e[0]), 3.0))],
    motions={f"b{i}.{m}": {i: v} for i in (0, 1) for m, v in (("squeeze", (_e[0], 0)), ("slide", (_e[1], 0)), ("rotate", ((0, 0), 1)))}, axes=_e, report="F, T of body 0 and F1, T1 of body 1, in every motion",
    named=dict(mid=((0., 0.), _t + np.pi / 2), face0=(.004 * _V(*_e[0]), _t + np.pi / 2), face1=(-.004 * _V(*_e[0]), _t + np.pi / 2)))
# S2 thin parts. Held in a stream: the four sides move at (1, 0) (the earlier set C2). Moving in a closed box: off its centre, so that the matrix is full
for a in (0.5, 0.25, 0.1):
    CASES[f"S2.stream.a{a}"] = dict(letter="S2", eq="stokes", box=box(-12, 12, -12, 12, velocity=(1., 0.)), bodies=[rigid(disc((0, 0), a))], motions=dict(stream={}), report="F, T", named=dict(top=((0, a - .001), 0.0)))
    CASES[f"S2.a{a}"] = dict(_xy(letter="S2"), box=box(-12, 12, -12, 12), bodies=[rigid(disc((5.0, -4.0), a))], named=dict(top=((5., -4 + a - .001), 0.0), middle=((5., -4.), 0.0)))
for g in (0.1, 0.03): CASES[f"S2.a0.1.g{g}"] = dict(_xy(letter="S2"), box=box(-12, 12, 0, 24), bodies=[rigid(disc((0, .1 + g), .1))], named=dict(_facing(0, g), top=((0, g + .199), 0.0)))
for k, A in (("square", .1), ("plate", 2.0)):
    CASES[f"S2.{k}"] = dict(_xy(letter="S2"), box=box(-12, 12, -12, 12), bodies=[rigid(rectangle(A, .1, (5.0, -4.0)))], sharp=True, named=dict(inside=((5., -3.901), 0.0), outside=((5., -3.899), 0.0), middle=((5., -4.), 0.0)))
# S3 facing surfaces of one body. the earlier set grooved body and slotted block; a finned disc
_g = np.deg2rad(20); _ga = (tuple(_rot((1, 0), _g)), tuple(_rot((0, 1), _g))); _q = np.deg2rad(110)
def groove_named(b, wide=2.5, narrow=0.5, Y=(3., -3.)): return {f"{n}{k}": (b.world((X + w, y)), b.th + np.pi / 2) for n, X, y, f in (("wide", -3.5, Y[0], wide), ("narrow", 4., Y[1], narrow)) for k, w in (("mid", 0.), ("face", f / 2 - .001), ("inside", f / 2 + .001))}
def grooved_case(wide, narrow, c=(0.5, -0.7), th=_g):
    b = grooved(wide, narrow, c, th); X = 4 + np.array([0, 0, 0, .4 * narrow / 2]); return dict(letter="S3", eq="stokes", box=box(-20, 20, -18, 18), bodies=[rigid(b)], motions=dict(across={0: (_ga[0], 0)}, along={0: (_ga[1], 0)}, rotate={0: ((0, 0), 1)}), axes=_ga,
        points=b.world(np.stack([np.r_[-3.5, -3.5, -3.5, -3.0, X], [5, 3, 1, 4, -5.5, -4.5, -3, -4]], -1)), speed=dict(across=1., along=1., rotate=R), segments=groove_segments(b, wide, narrow), named=groove_named(b, wide, narrow), report="F, T, ug (see 'points'), jump (see find_jump)")
def groove_segments(b, wide, narrow):
    """(p, q) in world axes: across and along the grooves, and through the open fluid"""
    w, m = wide / 2, narrow / 2; s = [((-3.5 - w + .01, y), (-3.5 + w - .01, y)) for y in np.linspace(.3, 5.4, 12)] + [((4 - .98 * m, y), (4 + .98 * m, y)) for y in np.linspace(.7, -5.4, 12)]
    s += [((-3.5 + q * w, 5.9), (-3.5 + q * w, .3)) for q in (-.88, -.4, .01, .48)] + [((4 + q * m, -5.9), (4 + q * m, .7)) for q in (-.8, .028, .6)] + [((-3.6, 6.05), (-3.2, 9.)), ((-9.05, -5), (-9.4, 6)), ((9.1, -5), (9.4, 6)), ((-8, 6.3), (8, 6.2)), ((-8, -6.3), (8, -6.2)), ((3.9, -6.05), (4.4, -9.))]
    return [(b.world(p), b.world(q)) for p, q in s]
CASES["S3.grooved"] = grooved_case(2.5, 0.5)
_s = slotted((0.3, -0.4), _q)
CASES["S3.slots"] = dict(letter="S3", eq="stokes", box=box(-18, 18, -12, 12, left='t', right='t'), P_left=1.0, P_right=0.0, bodies=[rigid(_s)], motions=dict(flow={}), slots=dict(Q_wide=(-4.75, -2.25), Q_narrow=(3.75, 4.25)), named=groove_named(_s[0], Y=(0., 0.)),
    report="F, T, Q_left, Q_right (volume rates OUT through each end), Q_wide, Q_narrow (through each slot, positive to the right; see slot_flux)")
def finned_case(n=4, half=0.3, lean=0.0, c=(1.2, -0.8), th=0.2, b=None):
    f = finned(n, half=half, lean=lean, c=c, th=th); d = np.pi / n; k = np.array([0, 0, 1, 1, 2, 2, 3, 3]) % n; r = _V(4.4, 5.5, 5.0, 4.6, 5.8, 4.8, 5.2, 5.6); a = 2 * np.pi * k / n + d * _V(1, 1, .6, 1.4, 1, 1.3, 1, .7) + lean * (r - 4) / r
    p = _rot((4., 0.), th) + f.c; t = th + lean; m = _V(-np.sin(t), np.cos(t)); p = p + _rot((1., 0.), t)
    return dict(letter="S3", eq="stokes", box=b or box(-12, 12, -11, 11), bodies=[rigid(f)], motions=dict(x={0: ((1, 0), 0)}, y={0: ((0, 1), 0)}, spin={0: ((0, 0), 1)}), axes=((1, 0), (0, 1)), points=f.world(np.stack([r * np.cos(a), r * np.sin(a)], -1)), speed=dict(x=1., y=1., spin=R),
        named=dict(finmid=(p, t), fininside=(p + (half - .001) * m, t), finoutside=(p + (half + .001) * m, t)), report="F, T, ug (see 'points')")
CASES["S3.finned"] = finned_case()
# S5 open ends (the earlier set C5): walls top and bottom, the left end pushed by P: s n = -P n there, s n = 0 at the right. S5.source: no push, a volume source
def source(x): w = 1 - ((np.asarray(x)[..., 0] + 10) ** 2 + (np.asarray(x)[..., 1] - 2) ** 2) / 9.0; return np.where(w > 0, w, 0) ** 4      # div u = q
SOURCE_TOTAL = 9 * np.pi / 5
def channel(r, y, P=1.0, src=None): return dict(letter="S5", eq="stokes", box=box(-20, 20, -8, 8, left='t', right='t'), bodies=[rigid(disc((0, y), r))], P_left=P, P_right=0.0, source=src, motions=dict(flow={}), report="F, T, Q_left, Q_right" + (", q_total (your own integral of the source)" if src else ""),
    named=dict(filmmid=((0, .5 * (y + r + 8)), 0.0), filmwall=((0, 7.999), 0.0), filmface=((0, y + r + .001), 0.0), inside=((0, y + r - .001), 0.0)))
CASES["S5.b20"] = channel(1.6, 0.0); CASES["S5.b90"] = channel(7.2, 0.3); CASES["S5.source"] = channel(1.6, 0.0, 0.0, source)
# ------------------------------------------------------------------ S4: soft bodies, small movements ('linear', at rest at t = 0, rho = rho_s = 1)
G_S, BETA, T_LOAD = 0.25, 1e-6, 40.0
S4_TIMES = tuple(float(t) for t in range(5, 85, 5))
def soft(curves, nu, G, rho_s=1.0): p = rigid(curves); return dict(p, kind="soft", nu=nu, G=G, lam=2 * G * nu / (1 - 2 * nu), rho_s=rho_s)
def pulse(t): return np.sin(np.pi * t / T_LOAD) ** 2 if 0 <= t <= T_LOAD else 0.0
def squeeze_load(X): X = np.asarray(X); return np.stack([0.5 * X[..., 0], -1.5 * X[..., 1]], -1)
def push(a, b): return lambda X: np.broadcast_to(_V(a, b), np.shape(X))
def bend_load(X): X = np.asarray(X); return np.stack([0 * X[..., 0], X[..., 0] ** 2 / 3 - 1], -1)
def s4_load(case, name, X, t):
    """(body number, force per area at the material point X given FROM THAT BODY'S CENTRE in world axes) at time t"""
    i, f = case["loads"][name]; return i, BETA * pulse(t) * f(X)
_ring = lambda r: np.array([(r, 0), (0, r), (0, -r), (r * np.sqrt(.5), r * np.sqrt(.5)), (r / 2, 0), (0, -r / 2)])
def soft_case(bodies, bx, loads, pts=None, **k):
    """'points': the material points, world positions at rest, body by body"""
    pts = np.concatenate([p["c"] + _ring(6. * np.sqrt(abs(_area(p["curves"][0])) / (36 * np.pi))) for p in bodies if p["kind"] == "soft"]) if pts is None else pts
    return dict(dict(letter="S4", eq="linear", rho=1.0, box=bx, bodies=bodies, loads=loads, motions={m: {} for m in loads}, points=pts, times=S4_TIMES, report="d[time][point][2] / BETA, v[time][point][2] / BETA, dA[time][soft body] / BETA (integral of div d over the body)"), **k)
def _gauss(q, m=40): t, w = np.polynomial.legendre.leggauss(m); t = np.concatenate([k + .5 + .5 * t for k in range(q.n)]); x, T = q.point(t) - q.c, q.tangent(t); return x, (x[:, 0] * T[:, 1] - x[:, 1] * T[:, 0]) * q.speed(t) * np.tile(w / 2, q.n)
def _area(q): return float(_gauss(q)[1].sum() / 2)
_open = lambda x0, x1, y0, y1: box(x0, x1, y0, y1, top='t')                                         # the top is open, traction zero, so that a soft body can change its area
for nu in (0.3, 0.45, 0.4999): CASES[f"S4.disc.nu{nu}"] = soft_case([soft(disc((0, 0), R), nu, G_S)], _open(-12, 12, -12, 12), dict(squeeze=(0, squeeze_load)), named=dict(face=((0., 5.999), 0.0), outside=((0., 6.001), 0.0)))
for g in (0.5, 0.1):
    for nu in (0.3, 0.4999): CASES[f"S4.wall.g{g}.nu{nu}"] = soft_case([soft(disc((0, R + g), R), nu, G_S)], _open(-12, 12, 0, 22), dict(towards=(0, push(0, -1)), along=(0, push(1, 0))), named=_facing(0, g))
_u = _V(np.cos(np.deg2rad(25)), np.sin(np.deg2rad(25)))
for nu in (0.3, 0.4999): CASES[f"S4.pair.nu{nu}"] = soft_case([soft(disc(-4.15 * _u, 4.), nu, G_S), soft(disc(4.15 * _u, 4.), nu, G_S)], _open(-14, 14, -11, 11), dict(push=(0, push(*_u))), named=dict(mid=((0., 0.), np.deg2rad(115)), face0=(-.149 * _u, np.deg2rad(115)), face1=(.149 * _u, np.deg2rad(115))))
# a soft plate 6 x 0.6 over all, ends rounded by 0.3, bent by a load with no net force; stiffer (G = 10), or the fluid alone would decide its shape
CASES["S4.plate"] = soft_case([soft(stadium(2.7, .3), .3, 10.0)], _open(-12, 12, -12, 12), dict(bend=(0, bend_load)), np.array([(3., 0.), (-3., 0.)]), report="d[time][point][2] / BETA at the two tips; v and dA as extra fields if you like", named=dict(mid=((0., 0.), 0.0), inside=((0., .299), 0.0), outside=((0., .301), 0.0)))

# ------------------------------------------------------------------ S6: motion
def start_velocity(case, x, e=1e-5):
    """the start field: u = (dpsi/dy, -dpsi/dx), psi = S(d / 5) [Vx y - Vy x - Om r^2 / 2 + E x y], x, y from the centre, d the distance from the body: rigid (or straining)
    inside it, zero 5 cells away. By central differences, accurate to about 1e-9. Cases without V0 start from rest."""
    b, V, Om, E = case["bodies"][0], case["V0"], case["Om0"], case.get("E0", 0.0)
    def psi(x): r = x - b["c"]; q = np.clip(np.maximum(piece_sd(b, x), 0) / 5, 0, 1); return (1 - q ** 3 * (10 - 15 * q + 6 * q * q)) * (V[0] * r[..., 1] - V[1] * r[..., 0] - .5 * Om * (r ** 2).sum(-1) + E * r[..., 0] * r[..., 1])
    x = np.asarray(x, float); ex, ey = _V(e, 0), _V(0, e); return np.stack([(psi(x + ey) - psi(x - ey)) / (2 * e), -(psi(x + ex) - psi(x - ex)) / (2 * e)], -1)
def _inertia(q): x, w = _gauss(q); return float(((x ** 2).sum(1) * w).sum() / 4)                         # polar second moment of area about the centre
def free(q, rho_b, force=(0., 0.)): p = rigid(q); return dict(p, free=True, rho_b=rho_b, mass=rho_b * _area(q), inertia=rho_b * _inertia(q), force=tuple(force))      # force: a constant outside force through its centre
_mo = lambda bx, bodies, dt, T, **k: dict(letter="S6", eq="ns", rho=1.0, box=bx, bodies=bodies, dt=dt, T=T, dts=(2 * dt, dt, dt / 2), steps=round(T / dt), motions={"-": {}}, **k)
# a. drift: box, bodies and fluid all start and stay at V. Exact: u = V, p = 0. The box moves over the lattice with everything else
S6A_V = (1.0, 0.37); _d6 = lambda: disc((0, 0), R)
for k, b in [("held", rigid(_d6()))] + [(f"free{r}", free(_d6(), r)) for r in (0.3, 1.0, 3.0)] + [("soft", soft(_d6(), .3, 10.0))]:
    CASES[f"S6a.{k}"] = _mo(box(-12, 12, -10, 10, velocity=S6A_V), [b], 0.25, 3.0, drift=S6A_V, box_moves=True, scale=4 * np.pi * float(np.hypot(*S6A_V)), report="F_steps[step][2], T_steps[step]: held: the fluid's force; free and soft: the rate of change of the body's momentum")
    if k == "held": CASES["S6a.held"]["pose"] = lambda t: (t * _V(*S6A_V), 0.0, _V(*S6A_V), 0.0)
# b. the earlier set stadium (half-length 2, radius 4) on a prescribed path, from rest. N = V^2 dt / nu
def path(t, c0, th0, d, V, turns, T):
    """centre, angle, velocity, spin: travel V T / 2 along the direction d and 'turns' radians in all, both as sin^2(pi t / T)"""
    w = np.pi / T; I = .5 * t - np.sin(2 * w * t) / (4 * w); s = np.sin(w * t) ** 2; e = _V(np.cos(d), np.sin(d)); O = 2 * turns / T; return _V(*c0) + V * I * e, th0 + O * I, V * s * e, O * s
_pb = lambda t: path(t, (-2.5, -1.0), 0.3, np.deg2rad(25), 5.0, 1.0, 2.0)
for N, dt in (("0.1", .004), ("1", .04), ("10", .4)):
    CASES[f"S6b.N{N}"] = _mo(box(-20, 20, -16, 16), [rigid(stadium(2, 4, (-2.5, -1.0), 0.3))], dt, 2.0, pose=_pb, report="t[step], F[step][2], T[step]: the fluid's force on the body, WITHOUT the body's own inertia; t: the instant your force belongs to")
    if N == "10": CASES["S6b.N10"]["read_only"] = True
# c. released with speed and spin in still fluid
_say_c = "t[step], c[step][2], th[step], U[step][2], Om[step] (centre, angle, velocity, spin at the end of each step), E[0..steps]: kinetic energy of fluid and body"
for r in (0.3, 1.0, 3.0):
    CASES[f"S6c.disc.rho{r}"] = _mo(box(-14, 14, -13, 13), [free(disc((-1, -.5), R), r)], .04, 2.0, V0=(2.0, 1.0), Om0=0.8, report=_say_c)
    CASES[f"S6c.stadium.rho{r}"] = _mo(box(-14, 14, -13, 13), [free(stadium(2, 4, (-1, -.5), .3), r)], .04, 2.0, V0=(4.0, 2.0), Om0=0.8, report=_say_c)
# d. the free soft disc in finite motion, and the body whose shape is prescribed (the earlier set C6d): its points go X -> (k X, Y / k), k = 1 + 0.15 sin(pi t), centre held
for nu in (0.3, 0.4999): CASES[f"S6d.soft{nu}"] = _mo(box(-14, 14, -13, 13), [soft(disc((-1, -.5), R), nu, 10.0)], .04, 2.0, V0=(2.0, 1.0), Om0=0.3, E0=0.4, report="E[0..steps]: kinetic plus elastic; W[1..steps] = 0; mass[0..steps] of the solid")
CASES["S6d.shape"] = _mo(box(-14, 14, -13, 13), [rigid(disc((-1, -.5), R))], .04, 2.0, V0=(0., 0.), Om0=0.0, E0=.15 * np.pi, shape=lambda t: ellipse((-1, -.5), R * (1 + .15 * np.sin(np.pi * t)), R / (1 + .15 * np.sin(np.pi * t))),
    surface_velocity=lambda x, t: (np.asarray(x) - (-1, -.5)) * _V(1, -1) * .15 * np.pi * np.cos(np.pi * t) / (1 + .15 * np.sin(np.pi * t)), report="E[0..steps], W[1..steps], W_total, system, work_from (see README)")
# e. a film in motion, quasi-steady Stokes, levels following
CASES["S6e.slide"] = dict(_mo(box(-18, 18, 0, 24), [rigid(disc((-1, R + .01), R))], .05, 2.0, pose=lambda t: (_V(-1 + t, R + .01), 0.0, _V(1., 0.), 0.0), report="t[step], F[step][2], T[step]"), eq="quasi", named=dict(mid=((-1., .005), 0.0)))
CASES["S6e.press"] = dict(_mo(box(-18, 18, 0, 24), [free(disc((0, R + .1), R), 1.0, (0., -2700.))], .02, 1.0, report="t[step], gap[step]: the least distance to the wall at the end of each step; no inertia: at every instant the fluid's force and torque balance the outside force"), eq="quasi")
# f. S3's finned body spinning 1.5 turns while it travels 3 cells, from rest. N = V^2 dt / nu with V the greatest speed of a fin tip
_pf = lambda t: path(t, (-1.4, -.6), 0.2, np.deg2rad(25), 3 / 40., 3 * np.pi, 80.0)
for N, dt in (("0.1", .05), ("1", .5)): CASES[f"S6f.N{N}"] = _mo(box(-12, 12, -11, 11), [rigid(finned(4, c=(-1.4, -.6), th=.2))], dt, 80.0, pose=_pf, report="t[step], F[step][2], T[step], as S6b")
# g. a soft disc of radius 3 carried along the lower wall of a channel, 0.3 from it at the start; all at rest at t = 0; the left end is pushed by P(t)
CASES["S6g"] = _mo(box(-14, 14, 0, 12, left='t', right='t'), [soft(disc((-6, 3.3), 3.0), .3, 10.0)], .04, 5.0, P_left=lambda t: 10. * (np.sin(np.pi * t / 2) ** 2 if t < 1 else 1.), P_right=0.0,
    report="t[step], c[step][2] (centre of mass), x[step][point][2] (positions of the material points), E[0..steps], W[1..steps] (work done by the pushed ends in the step)")
CASES["S6g"]["points"] = CASES["S6g"]["bodies"][0]["c"] + _ring(3.0)
# S7: the lattice AND every wanted size refined together, (h, scale of the wanted size) = (q, q)
S7 = dict(q=(2.0, 1.0, 0.5), cases=("S1.g1.0", "S1.g0.01", "S2.a0.1", "S3.finned", "S4.disc.nu0.3"))

# ------------------------------------------------------------------ helpers
def slot_flux(case, u, n=8, m=16):
    """{name: volume rate} through the middle section of each slot, from your velocity function u(points): n panels of m Gauss points"""
    b = case["bodies"][0]["curves"][0]; t, w = np.polynomial.legendre.leggauss(m); nx = b.world((0., -1.)) - b.world((0., 0.)); out = {}
    for k, (l, r) in case["slots"].items(): e = (r - l) / n; X = (l + e * (np.arange(n)[:, None] + .5 + .5 * t)).ravel(); out[k] = float(np.tile(w * e / 2, n) @ (np.asarray(u(b.world(np.stack([X, 0 * X], -1)))) @ nx))
    return out
def body_velocity(case, motion, i, x): U, Om = case["motions"][motion].get(i, ((0, 0), 0)); r = np.asarray(x) - case["bodies"][i]["c"]; return np.stack([U[0] - Om * r[..., 1], U[1] + Om * r[..., 0]], -1)
def find_jump(case, u, n=4001, eps=(1e-4, 1e-6, 1e-8)):
    """u: (N, 2) points -> (N, 2) velocities. On every segment the 5 widest steps between samples are bisected to pairs eps apart; the largest difference at each eps.
    A continuous field gives numbers that fall with eps."""
    out = np.zeros(len(eps))
    for p, q in case["segments"]:
        L = np.hypot(*(q - p)); t = np.linspace(0, 1, n); v = u(p + (q - p) * t[:, None]); d = np.hypot(*np.diff(v, axis=0).T)
        for i in np.argsort(-d)[:5]:
            a, b, va, vb = t[i], t[i + 1], v[i], v[i + 1]
            for k, e in enumerate(eps):
                while (b - a) * L > e:
                    m = .5 * (a + b); vm = u((p + (q - p) * m)[None])[0]
                    if np.hypot(*(vm - va)) >= np.hypot(*(vb - vm)): b, vb = m, vm
                    else: a, va = m, vm
                out[k] = max(out[k], np.hypot(*(vb - va)))
    return [float(z) for z in out]
def load_cases(path):
    """the CASES of any file written like this one"""
    import importlib.util as il; s = il.spec_from_file_location("cases_file", path); m = il.module_from_spec(s); s.loader.exec_module(m); return m.CASES
def self_test(CASES):
    rng = np.random.default_rng(0)
    for k, c in CASES.items():
        for p in [c["box"]] + c["bodies"]:
            for b in p["curves"]:
                e = 1e-6; t = rng.uniform(0, b.n, 400); t = t[np.minimum(t % 1, 1 - t % 1) > .01]; D = (b.point(t + e) - b.point(t - e)) / (2 * e); assert np.abs(D - b.tangent(t) * b.speed(t)[:, None]).max() < 1e-6, k
                dT = (b.tangent(t + e) - b.tangent(t - e)) / (2 * e) / b.speed(t)[:, None]; assert np.abs(dT + b.curvature(t)[:, None] * b.normal(t)).max() < 1e-4 * (1 + np.abs(b.curvature(t)).max()), k
                i = np.arange(b.n); assert np.abs(b.point(i + 1 - 1e-13) - b.point((i + 1) % b.n)).max() < 1e-9, (k, "not closed")
                z = b.polygon(.01); area = .5 * np.sum(z[:, 0] * np.roll(z[:, 1], -1) - z[:, 1] * np.roll(z[:, 0], -1)); assert (area > 0) == (p["kind"] != "wall"), k; assert b.distance(z).max() < 1e-9, k
                a = b.point(t) + 1e-4 * b.normal(t); assert (piece_sd(p, a) > 0).all() and (piece_sd(p, 2 * b.point(t) - a) < 0).all(), (k, "normal")
                turn = np.sum([b.curvature(j + (np.arange(400) + .5) / 400) @ b.speed(j + (np.arange(400) + .5) / 400) / 400 for j in range(b.n)]) + sum(w for _, w in b.corners()); assert abs(abs(turn) - 2 * np.pi) < 1e-3, (k, turn)
                if p["kind"] != "wall":
                    assert piece_sd(c["box"], z).min() > 0, k
                    for o in c["bodies"]:
                        if o is not p: assert piece_sd(o, z).min() > 0, k
        if "points" in c and not any(p["kind"] == "soft" for p in c["bodies"]): assert (fluid_sd(c, c["points"]) > .02).all(), k
        for p, q in c.get("segments", []): assert (fluid_sd(c, p + (q - p) * np.linspace(0, 1, 99)[:, None]) > 0).all(), k
        for h, hf in ((1., None), (1., .125), (.5, None)):
            for n, (ox, oy, a) in named_poses(c, h, hf).items():
                p, th = c["named"][n]; s = hf or h; X = (p[0] * np.cos(a) + p[1] * np.sin(a)) / s - ox * h / s, (-p[0] * np.sin(a) + p[1] * np.cos(a)) / s - oy * h / s; assert min(abs(v - round(v)) for v in X) < 1e-9 and 0 <= a < np.pi / 2, (k, n)
        if "pose" in c:                                                         # velocity and spin are the rates of the pose; the body stays in its box
            for t in np.linspace(.01, .99, 9) * c["T"]:
                a, b, m, e = c["pose"](t + 1e-6), c["pose"](t - 1e-6), c["pose"](t), 2e-6; assert np.abs((a[0] - b[0]) / e - m[2]).max() < 1e-6 and abs((a[1] - b[1]) / e - m[3]) < 1e-6, k
                if not c.get("box_moves"): assert all(piece_sd(c["box"], q.at(m[0], m[1]).polygon(.05)).min() > 0 for q in c["bodies"][0]["curves"]), (k, t)
        for n, (i, f) in c.get("loads", {}).items(): assert c["bodies"][i]["kind"] == "soft" and np.shape(f(c["points"])) == c["points"].shape
    print("geometry self test ok:", len(CASES), "cases")
if __name__ == "__main__":
    self_test(CASES)
    for k, c in CASES.items(): print(f"{k:18s} motions {list(c['motions'])}  named {list(c.get('named', {}))}  corners {sum(len(b.corners()) for p in c['bodies'] for b in p['curves'])}")
    print("jump of a smooth field", find_jump(CASES["S3.grooved"], np.sin))
