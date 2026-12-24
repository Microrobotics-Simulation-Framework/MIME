"""bench24: the shared 2-D test set, C1 to C7, as data. numpy only. No reference value is in this file.

UNITS. Length: the base cell (h = 1 at R = 6). mu = 1. Geometry never changes with h: refining means h = 0.5 on the same shapes.
LATTICE. Lines at X = h (i + ox), Y = h (j + oy), under ALL the geometry (walls and open ends too), where (X, Y) are the world axes turned by the pose's
angle a: x = X cos a - Y sin a, y = X sin a + Y cos a. lattice(id, name) -> (ox, oy, a). Names 0, 1, 2 are OFFSETS with a = 0, on every case; some cases have
more poses, by name, that put a lattice line inside a film or beside a face. You may turn the geometry by -a instead; report in WORLD axes always.
SIGNS. Fluid stress  s = -p I + 2 mu D(u),  D = (grad u + grad u^T) / 2, also where div u != 0 (no bulk term). n points out of the body, into the
fluid. F = int s n dS is the force BY THE FLUID ON THE BODY; T = int (x - c) x (s n) dS about the body's centre c, counter-clockwise positive.
A body moves with U + Om x (x - c) = (Ux - Om (y - cy), Uy + Om (x - cx)). Signed distances are POSITIVE IN THE FLUID.
EQUATIONS (per case, field 'eq'):
  'stokes'  0 = div s,  div u = q                                             (no inertia, no transport; q = 0 unless a source is given)
  'ns'      rho (du/dt + u . grad u) = div s,  div u = 0                      (inertia AND the convective term; both are in the reference)
  'linear'  rho du/dt = div s,  div u = 0, geometry frozen at t = 0           (inertia, NO convective term; infinitesimal motion)
"""
import numpy as np
R, MU = 6.0, 1.0
OFFSETS = ((0.0, 0.0), (0.37, 0.21), (0.52, 0.83))

def through(p, a=0.0, across=0.37):
    """the pose, at angle a, one of whose Y lines passes through the point p (h = 1)"""
    return (across, float((-p[0] * np.sin(a) + p[1] * np.cos(a)) % 1.0), float(a))
def lattice(cid, name): return (*OFFSETS[name], 0.0) if name in (0, 1, 2) else CASES[cid]['poses'][name]
def names(cid, gated=True): return ([] if CASES[cid].get('held_out') else [0, 1, 2]) + [n for n in CASES[cid].get('poses', {}) if not (gated and n in PROPOSED)]

# ------------------------------------------------------------------ shapes
class Disc:
    def __init__(s, c, r): s.c, s.r = np.array(c, float), float(r)
    def sd(s, x): return np.hypot(*(np.asarray(x) - s.c).T).T - s.r
    def inside(s, x): return s.sd(x) < 0
    def curve(s, n=400): a = 2 * np.pi * np.arange(n) / n; return s.c + s.r * np.stack([np.cos(a), np.sin(a)], -1)
class Pieces:
    """closed curve of lines and arcs, tangent-continuous, counter-clockwise. pieces: ('l', p, q) or ('a', centre, r, a0, a1, +1 convex / -1 concave).
    Local axes; placed by the centre c and the angle th."""
    def __init__(s, pieces, c=(0, 0), th=0.0): s.p, s.c, s.th = pieces, np.array(c, float), float(th)
    def at(s, c, th): return Pieces(s.p, c, th)
    def local(s, x):
        d = np.asarray(x, float) - s.c; k, m = np.cos(s.th), np.sin(s.th); return np.stack([k * d[..., 0] + m * d[..., 1], -m * d[..., 0] + k * d[..., 1]], -1)
    def world(s, X):
        X = np.asarray(X, float); k, m = np.cos(s.th), np.sin(s.th); return s.c + np.stack([k * X[..., 0] - m * X[..., 1], m * X[..., 0] + k * X[..., 1]], -1)
    def sd(s, x):
        X = s.local(x); best = np.full(X.shape[:-1], np.inf); sg = np.ones(X.shape[:-1])
        for q in s.p:
            if q[0] == 'l':
                a, b = np.array(q[1]), np.array(q[2]); L = np.hypot(*(b - a))
                if L < 1e-12: continue
                t = (b - a) / L; w = X - a; u = np.clip(w @ t, 0, L); e = w - u[..., None] * t; d = np.hypot(e[..., 0], e[..., 1]); g = np.where(w[..., 0] * t[1] - w[..., 1] * t[0] >= 0, 1.0, -1.0)
            else:
                _, c, r, a0, a1, o = q; w = X - np.array(c); rr = np.hypot(w[..., 0], w[..., 1]); am = 0.5 * (a0 + a1); hw = 0.5 * abs(a1 - a0)
                da = (np.arctan2(w[..., 1], w[..., 0]) - am + np.pi) % (2 * np.pi) - np.pi; d = np.where(np.abs(da) <= hw + 1e-12, np.abs(rr - r), np.inf); g = np.where(o * (rr - r) >= 0, 1.0, -1.0)
            m = d < best; best = np.where(m, d, best); sg = np.where(m, g, sg)
        return sg * best
    def inside(s, x): return s.sd(x) < 0
    def curve(s, ds=0.05):
        out = []
        for q in s.p:
            if q[0] == 'l':
                a, b = np.array(q[1]), np.array(q[2]); n = int(np.ceil(np.hypot(*(b - a)) / ds)); t = np.arange(n)[:, None] / max(n, 1); out.append(a + (b - a) * t)
            else:
                _, c, r, a0, a1, o = q; n = max(8, int(np.ceil(abs(a1 - a0) * r / ds))); t = a0 + (a1 - a0) * np.arange(n) / n; out.append(np.array(c) + r * np.stack([np.cos(t), np.sin(t)], -1))
        return s.world(np.concatenate(out))
def fillet(poly, rad):
    """counter-clockwise polygon with each corner rounded by its radius -> pieces"""
    P = np.array(poly, float); n = len(P); ends, arcs = [], []
    for i in range(n):
        p, a, b, r = P[i], P[i - 1], P[(i + 1) % n], rad[i]; u = (p - a) / np.hypot(*(p - a)); v = (b - p) / np.hypot(*(b - p))
        cr = u[0] * v[1] - u[1] * v[0]; o = 1 if cr > 0 else -1; tl = r * np.tan(0.5 * np.arccos(np.clip(u @ v, -1, 1))); s, e = p - tl * u, p + tl * v
        c = s + o * r * np.array([-u[1], u[0]]); a0 = np.arctan2(*(s - c)[::-1]); a1 = a0 + o * np.arccos(np.clip(u @ v, -1, 1)); ends.append((s, e)); arcs.append(('a', tuple(c), r, a0, a1, o))
    out = []
    for i in range(n): out += [arcs[i], ('l', tuple(ends[i][1]), tuple(ends[(i + 1) % n][0]))]
    return out
def stadium(a, t, c=(0, 0), th=0.0): return Pieces([('l', (-a, -t), (a, -t)), ('a', (a, 0.), t, -np.pi / 2, np.pi / 2, 1), ('l', (a, t), (-a, t)), ('a', (-a, 0.), t, np.pi / 2, 1.5 * np.pi, 1)], c, th)
def groove_body(wide=True, narrow=True, c=(0, 0), th=0.0):
    """block 18 x 12, corners rounded 2; a groove 2.5 wide from the top (centre line X = -3.5) and one 0.5 wide from the bottom (X = 4), both 7 deep with
    round bottoms; mouths rounded 0.5. Along the groove = local Y; across = local X. c is the block's centre."""
    p, r = [(-9, -6)], [2.0]
    if narrow: p += [(3.75, -6), (3.75, 1), (4.25, 1), (4.25, -6)]; r += [.5, .25, .25, .5]
    p += [(9, -6), (9, 6)]; r += [2., 2.]
    if wide: p += [(-2.25, 6), (-2.25, -1), (-4.75, -1), (-4.75, 6)]; r += [.5, 1.25, 1.25, .5]
    p += [(-9, 6)]; r += [2.0]; return Pieces(fillet(p, r), c, th)
class Union:
    """several closed curves moving as one rigid body"""
    def __init__(s, parts, c): s.parts, s.c = parts, np.array(c, float)
    def sd(s, x): return np.min([p.sd(x) for p in s.parts], axis=0)
    def inside(s, x): return s.sd(x) < 0
    def curve(s, ds=0.05): return np.concatenate([p.curve(ds) for p in s.parts])
def slotted_body(c, th, wide=True, narrow=True):
    """the 18 x 12 block of groove_body with both grooves cut right through: three blocks, rigidly joined (out of plane), slots 2.5 and 0.5 wide and 12 long"""
    e = [-9] + ([-4.75, -2.25] if wide else []) + ([3.75, 4.25] if narrow else []) + [9]; P = []
    for i in range(0, len(e), 2):
        l, r = e[i], e[i + 1]; a, b = (2. if l == -9 else .5), (2. if r == 9 else .5); P.append(Pieces(fillet([(l, -6), (r, -6), (r, 6), (l, 6)], [a, b, b, a]), c, th))
    return Union(P, c)
class Ellipse:
    """semi-axes a, b along x, y; signed distance by Newton on the foot's angle"""
    def __init__(s, c, a, b): s.c, s.a, s.b = np.array(c, float), a, b
    def sd(s, x):
        X = np.abs(np.asarray(x, float) - s.c); u, v = X[..., 0], X[..., 1]; lo, hi = np.zeros_like(u), np.full_like(u, np.pi / 2)
        f = lambda t: (s.b ** 2 - s.a ** 2) * np.sin(t) * np.cos(t) + s.a * u * np.sin(t) - s.b * v * np.cos(t)
        for _ in range(60): t = .5 * (lo + hi); g = f(t) > 0; hi = np.where(g, t, hi); lo = np.where(g, lo, t)
        return np.where((u / s.a) ** 2 + (v / s.b) ** 2 >= 1, 1., -1.) * np.hypot(u - s.a * np.cos(t), v - s.b * np.sin(t))
    def inside(s, x): return s.sd(x) < 0
    def curve(s, n=800): t = 2 * np.pi * np.arange(n) / n; return s.c + np.stack([s.a * np.cos(t), s.b * np.sin(t)], -1)
class Box:
    """the fluid's outer rectangle; sides: 'v' = velocity given (no slip), 't' = traction given. sd > 0 inside"""
    def __init__(s, x0, x1, y0, y1, left='v', right='v', bottom='v', top='v'): s.b = (x0, x1, y0, y1); s.sides = dict(left=left, right=right, bottom=bottom, top=top)
    def sd(s, x):
        x = np.asarray(x, float); x0, x1, y0, y1 = s.b; dx = np.minimum(x[..., 0] - x0, x1 - x[..., 0]); dy = np.minimum(x[..., 1] - y0, y1 - x[..., 1])
        return np.where((dx >= 0) & (dy >= 0), np.minimum(dx, dy), -np.hypot(np.minimum(dx, 0), np.minimum(dy, 0)))
    def moved(s, d): x0, x1, y0, y1 = s.b; return Box(x0 + d[0], x1 + d[0], y0 + d[1], y1 + d[1], **s.sides)
def fluid_sd(case, x): return np.min([case['box'].sd(x)] + [b.sd(x) for b in case['bodies']], axis=0)

# ------------------------------------------------------------------ cases: id -> dict(eq, box, bodies, ...)
CASES = {}
_rot = lambda v, th: (v[0] * np.cos(th) - v[1] * np.sin(th), v[0] * np.sin(th) + v[1] * np.cos(th))
# C1: one cylinder over the bottom wall of a closed box at rest; a pair, body 0 moving, body 1 held
for g in (1.0, 0.1, 0.01):
    CASES[f"C1.g{g}"] = dict(letter="C1", eq="stokes", box=Box(-18, 18, 0, 24), bodies=[Disc((0, R + g), R)], line=0.01, hs=(1.0,) if g < 1 else (2.0, 1.0, 0.5),
        motions=dict(slide=((1, 0), 0), squeeze=((0, 1), 0), rotate=((0, 0), 1)), axes=((1, 0), (0, 1)), report="F, T")
for g in (0.1, 0.01): CASES[f"C1.g{g}"]['poses'] = dict(mid=through((0, g / 2)))                # a line half way across the film, parallel to the wall
CASES["C1.g1.0"]['poses'] = dict(wall=through((0, 0.001)))                                      # a line 0.001 from the wall, and one 0.001 from the disc
CASES["C1.g0.01"]['poses']['tilt'] = through((0, 0.005), np.deg2rad(0.3))                       # lattice turned 0.3 degree; the line leaves the wall at x = -0.95, inside the film
# C1H, held out (Amendment 7): two more gaps, on these two lattices only, in a file of their own (C1H.json); run once, after every rule and number of the method is frozen
for g in (0.03, 0.3):
    CASES[f"C1.g{g}"] = dict(CASES["C1.g0.1"], letter="C1H", held_out=True, bodies=[Disc((0, R + g), R)], poses=dict(held=(0.71, 0.13, 0.0), tilt1=through((0, g / 2), np.deg2rad(1.0))))      # tilt1: the line crosses the middle of the film at 1 degree
_t = np.pi / 6; _e = ((np.cos(_t), np.sin(_t)), (-np.sin(_t), np.cos(_t))); _s = R + 0.005
CASES["C1.pair"] = dict(letter="C1", eq="stokes", box=Box(-24, 24, -20, 20), bodies=[Disc((_s * _e[0][0], _s * _e[0][1]), R), Disc((-_s * _e[0][0], -_s * _e[0][1]), R)], line=0.02, hs=(1.0,),
    motions=dict(squeeze=(_e[0], 0), slide=(_e[1], 0), rotate=((0, 0), 1)), axes=_e, report="F, T of body 0 (moving) and F1, T1 of body 1 (held)")
# C2: strand held in a stream: u = (1, 0) on all four sides, zero on the strand
for a in (0.5, 0.25, 0.1): CASES[f"C2.a{a}"] = dict(letter="C2", eq="stokes", box=Box(-12, 12, -12, 12), bodies=[Disc((0, 0), a)], side_velocity=(1.0, 0.0), line=0.02, hs=(1.0,), motions=dict(stream=((0, 0), 0)), report="F")
# C3: the grooved body, turned 20 degrees to the lattice, moving in a closed box at rest. C3.wide (no narrow groove) serves C7
_g = np.deg2rad(20)
for k, nar in (("both", True), ("wide", False)):
    CASES[f"C3.{k}"] = dict(letter="C3" if nar else "C7", eq="stokes", box=Box(-20, 20, -18, 18), bodies=[groove_body(True, nar, (0.5, -0.7), _g)], line=0.02, hs=(1.0,) if nar else (2.0, 1.0, 0.5),
        motions=dict(across=(_rot((1, 0), _g), 0), along=(_rot((0, 1), _g), 0), rotate=((0, 0), 1)), axes=(_rot((1, 0), _g), _rot((0, 1), _g)), report="F, T; for C3.both also jump (see find_jump) and ug (see groove_points)")
# C3.slots: the grooves cut through, body held in a channel (walls y = +-12), pushed from the left by P = 1; slots run along the flow, 20 degrees off
_q = np.deg2rad(110)
CASES["C3.slots"] = dict(letter="C3", eq="stokes", box=Box(-18, 18, -12, 12, left='t', right='t'), bodies=[slotted_body((0.3, -0.4), _q)], P_left=1.0, P_right=0.0, line=0.02, hs=(1.0,), motions=dict(flow=((0, 0), 0)),
    report="F, Q_left, Q_right, Q_wide, Q_narrow: the last two = volume rate through each slot's middle section, positive to the right (see slot_flux)")
def slot_flux(u, n=8, m=16):
    """Q_wide, Q_narrow of C3.slots from your velocity function u(points): n panels of m Gauss points across each slot's middle"""
    b = CASES["C3.slots"]["bodies"][0].parts[0]; t, w = np.polynomial.legendre.leggauss(m); out = []; nx = b.world(np.array([0., -1.])) - b.world(np.array([0., 0.]))
    for l, r in ((-4.75, -2.25), (3.75, 4.25)): e = (r - l) / n; X = (l + e * (np.arange(n)[:, None] + .5 + .5 * t)).ravel(); out.append(float(np.tile(w * e / 2, n) @ (u(b.world(np.stack([X, 0 * X], -1))) @ nx)))
    return out
# C4: elastic disc, free, in a box whose TOP is open (traction zero); everything at rest at t = 0
G_S, BETA, T_LOAD = 0.25, 1e-6, 40.0
def lame(nu): return G_S, 2 * G_S * nu / (1 - 2 * nu)
def c4_load(X, t, beta=BETA):
    """force per area on the solid at material point X (relative to the disc's centre): a squeeze plus a stretch, smooth pulse, zero after T_LOAD"""
    s = np.sin(np.pi * t / T_LOAD) ** 2 if 0 <= t <= T_LOAD else 0.0; X = np.asarray(X); return beta * s * np.stack([0.5 * X[..., 0], -1.5 * X[..., 1]], -1)
C4_POINTS = np.array([(6, 0), (0, 6), (0, -6), (6 * np.sqrt(.5), 6 * np.sqrt(.5)), (3, 0), (0, -3)], float)      # relative to the disc's centre
C4_TIMES = tuple(float(t) for t in range(5, 85, 5))
for nu in (0.3, 0.45, 0.4999):
    CASES[f"C4.nu{nu}"] = dict(letter="C4", eq="linear", rho=1.0, rho_s=1.0, nu=nu, G=G_S, lam=lame(nu)[1], box=Box(-12, 12, -12, 12, top='t'), bodies=[Disc((0, 0), R)], soft=True, line=0.02, line_volume=0.05,
        hs=(1.0,) if nu != .3 else (2.0, 1.0, 0.5), load=c4_load, points=C4_POINTS, times=C4_TIMES, report="d[time][point][2] / BETA, v[time][point][2] / BETA, dA[time] / BETA with dA = int_disc div d")
# C5: channel, left end pushed: s n = -P n there, s n = 0 at the right; walls top and bottom; cylinder held. C5.source: no push, a volume source
C5_P, C5_SRC = 1.0, dict(c=(-10.0, 2.0), a=3.0, q0=1.0)
def c5_source(x): w = 1 - ((np.asarray(x)[..., 0] + 10) ** 2 + (np.asarray(x)[..., 1] - 2) ** 2) / 9.0; return np.where(w > 0, w, 0) ** 4         # div u = q; total = 9 pi / 5
C5_TOTAL = 9 * np.pi / 5
for k, r, y, P in (("b20", 1.6, 0.0, C5_P), ("b90", 7.2, 0.3, C5_P), ("source", 1.6, 0.0, 0.0)):
    CASES[f"C5.{k}"] = dict(letter="C5", eq="stokes", box=Box(-20, 20, -8, 8, left='t', right='t'), bodies=[Disc((0, y), r)], P_left=P, P_right=0.0, source=c5_source if k == "source" else None, line=0.01, hs=(1.0,),
        motions=dict(flow=((0, 0), 0)), report="F, Q_left, Q_right (volume rates OUT through each end)" + (", q_total (your own integral of the source)" if k == "source" else ""))
# C6a: disc (density 1 and 3), box sides and fluid all start and stay at V: exact u = V, p = 0. The box moves over the lattice with the body
C6A_V = (1.0, 0.37)
for rb in (1.0, 3.0): CASES[f"C6a.rho{rb:g}"] = dict(letter="C6", eq="ns", rho=1.0, rho_b=rb, box=Box(-12, 12, -10, 10), bodies=[Disc((0, 0), R)], V=C6A_V, dt=0.25, steps=12, hs=(1.0,), scale=4 * np.pi * float(np.hypot(*C6A_V)), report="F_steps[step][2], T_steps[step]")
# C6b: stadium (half-length 2, radius 4) on a prescribed path in a closed box at rest, fluid at rest at t = 0
C6B = dict(Vm=5.0, Om=1.0, T=2.0, dir=np.deg2rad(25), c0=(-2.5, -1.0), th0=0.3)
def c6b_pose(t):
    """centre, angle, velocity, spin at t in [0, 2]"""
    k = C6B; w = np.pi / k['T']; I = 0.5 * t - np.sin(2 * w * t) / (4 * w); s = np.sin(w * t) ** 2; e = np.array([np.cos(k['dir']), np.sin(k['dir'])])
    return np.array(k['c0']) + k['Vm'] * I * e, k['th0'] + k['Om'] * I, k['Vm'] * s * e, k['Om'] * s
for n, dt in (("0.1", 0.004), ("1", 0.04), ("10", 0.4)):
    CASES[f"C6b.N{n}"] = dict(letter="C6", eq="ns", rho=1.0, box=Box(-20, 20, -16, 16), bodies=[stadium(2, 4, C6B['c0'], C6B['th0'])], pose=c6b_pose, dt=dt, T=2.0, line=0.02, hs=(1.0,),
        report="t[step], F[step][2], T[step]: the fluid's force on the body (NOT the body's own inertia); t = the instant your force belongs to (end or middle of the step)")
# C6c, C6d: energy. Start field from a stream function: rigid (or straining) inside the body, zero 5 cells away and beyond.
def _S(q): q = np.clip(q, 0, 1); return 1 - q ** 3 * (10 - 15 * q + 6 * q * q)
def start_velocity(case, x, e=1e-5):
    """u = (dpsi/dy, -dpsi/dx), psi = S(d / 5) [Vx y - Vy x - Om r^2 / 2 + E x y], x, y from the centre; by central differences (accurate to about 1e-9)"""
    b = case['bodies'][0]; V, Om, E = case['V0'], case['Om0'], case.get('E0', 0.0)
    def psi(x): r = x - b.c; return _S(np.maximum(b.sd(x), 0) / 5) * (V[0] * r[..., 1] - V[1] * r[..., 0] - .5 * Om * (r ** 2).sum(-1) + E * r[..., 0] * r[..., 1])
    x = np.asarray(x, float); ex, ey = np.array([e, 0]), np.array([0, e]); return np.stack([(psi(x + ey) - psi(x - ey)) / (2 * e), -(psi(x + ex) - psi(x - ex)) / (2 * e)], -1)
_eb = dict(letter="C6", eq="ns", rho=1.0, box=Box(-14, 14, -13, 13), hs=(1.0,), report="E[0..steps]: kinetic plus elastic, fluid and body; W[1..steps]: work done ON the system in the step (zero for c and for the soft disc). shape: also W_total = sum of W, system, work_from (see README)")
for dt in (0.04, 0.4):
    for rb in (1.0, 3.0): CASES[f"C6c.rho{rb:g}.dt{dt}"] = dict(_eb, rho_b=rb, bodies=[stadium(2, 4, (-1, -.5), .3)], free=True, V0=(4.0, 2.0), Om0=0.8, dt=dt, steps=round(2 / dt))
    for nu in (0.3, 0.4999): CASES[f"C6d.soft{nu}.dt{dt}"] = dict(_eb, rho_s=1.0, nu=nu, G=G_S * 40, lam=40 * lame(nu)[1], soft=True, bodies=[Disc((-1, -.5), R)], free=True, V0=(2.0, 1.0), Om0=0.3, E0=0.4, dt=dt, steps=round(2 / dt),
        solid_energy="W(F) = G/2 (|F|^2 - 2 - 2 ln J) + lam/2 (ln J)^2 per reference area, plane strain, FINITE motion")
    # prescribed shape: the disc's points go X -> (k X, Y / k), k = 1 + 0.15 sin(pi t); centre held; the start field is the matching strain (E0 = k'(0))
    CASES[f"C6d.shape.dt{dt}"] = dict(_eb, bodies=[Disc((-1, -.5), R)], shape=lambda t: Ellipse((-1, -.5), R * (1 + .15 * np.sin(np.pi * t)), R / (1 + .15 * np.sin(np.pi * t))), V0=(0, 0), Om0=0.0, E0=0.15 * np.pi,
        surface_velocity=lambda x, t: (np.asarray(x) - (-1, -.5)) * np.array([1, -1]) * .15 * np.pi * np.cos(np.pi * t) / (1 + .15 * np.sin(np.pi * t)), dt=dt, steps=round(2 / dt), rho_b=1.0)
# Amendment 4 poses. The 0.5 slot runs at 20 degrees: the lattice is turned to it.
PROPOSED = ()                                                               # poses listed here would be known but not gated
_b = CASES["C3.slots"]['bodies'][0].parts[0]; _w = lambda X, Y=0.: _b.world(np.array([X, Y])); _d = np.deg2rad(20)
CASES["C3.slots"]['poses'] = dict(slotmid=through(_w(4.0), _d), slotface=through(_w(4.249), _d), slottilt=through(_w(4.0), _d + np.deg2rad(0.3)))
_b2 = CASES["C3.both"]['bodies'][0]; _w2 = lambda X: _b2.world(np.array([X, -3.]))                    # the groove runs along local Y, at 110 degrees: X lines are parallel to it, so turn by 110
CASES["C3.both"]['poses'] = dict(groovemid=through(_w2(4.0), np.deg2rad(110)), grooveface=through(_w2(4.249), np.deg2rad(110)))
CASES["C5.b90"]['poses'] = dict(filmmid=through((0, 7.75)), filmwall=through((0, 7.999)))        # the 0.5 film over the cylinder
CASES["C2.a0.1"]['poses'] = dict(strandface=through((0, 0.099)))
C7 = ("C1.g1.0", "C3.wide", "C4.nu0.3")                                    # each at h = 2, 1, 0.5

# ------------------------------------------------------------------ helpers
def groove_points():
    """8 points in the grooves of C3.both, world axes: report ug[point][2] = u minus the body's velocity there"""
    b = CASES["C3.both"]["bodies"][0]; return b.world(np.array([(-3.5, 5), (-3.5, 3), (-3.5, 1), (-3.0, 4), (4, -5.5), (4, -4.5), (4, -3), (4.1, -4)], float))
def jump_segments(case=None):
    """segments across and along the grooves, and through the open fluid, as (p, q) in world axes"""
    b = CASES["C3.both"]["bodies"][0]; s = [((-4.74, y), (-2.26, y)) for y in np.linspace(.3, 5.4, 12)] + [((3.755, y), (4.245, y)) for y in np.linspace(.7, -5.4, 12)] + [((-3.5 + q, 5.9), (-3.5 + q, -.3)) for q in (-1.1, -.5, 0.013, .6)] + [((4 + q, -5.9), (4 + q, .7)) for q in (-.2, .007, .15)]
    s += [((-3.6, 6.05), (-3.2, 9.)), ((-9.05, -5), (-9.4, 6)), ((9.1, -5), (9.4, 6)), ((-8, 6.3), (8, 6.2)), ((-8, -6.3), (8, -6.2)), ((3.9, -6.05), (4.4, -9.))]
    return [(b.world(p), b.world(q)) for p, q in s]
def find_jump(u, n=4001, eps=(1e-4, 1e-6, 1e-8)):
    """u: callable, (N, 2) points -> (N, 2) velocities at unit body speed. On every segment, take the 5 widest steps between neighbouring samples and
    bisect each down to a pair eps apart. Returns the largest difference at each eps: a continuous field gives numbers that fall with eps."""
    out = np.zeros(len(eps))
    for p, q in jump_segments():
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
def runs(letter):
    """every (case id, h, offset or pose name, motion) a complete record of this letter holds; C7 reads its own file, not those of C1, C3, C4"""
    ids = C7 if letter == "C7" else [k for k, c in CASES.items() if c['letter'] == letter]; out = []
    for k in ids:
        for h in (CASES[k]['hs'] if letter == "C7" else (1.0,)):
            for o in ([0, 1, 2] if letter == "C7" else names(k)): out += [(k, h, o, m) for m in CASES[k].get('motions', {"-": 0})]
    return out
if __name__ == "__main__":
    for L in ("C1", "C1H", "C2", "C3", "C4", "C5", "C6", "C7"): print(L, len(runs(L)), "runs;", ", ".join(dict.fromkeys(r[0] for r in runs(L))))
    rng = np.random.default_rng(0)
    for k, c in CASES.items():                                             # self test: curve on sd = 0, gradient one, inside test by winding, bodies in the box
        for b in c['bodies'] + ([c['shape'](.5)] if 'shape' in c else []):
            z = b.curve(4000) if not isinstance(b, (Pieces, Union)) else b.curve(); assert np.abs(b.sd(z)).max() < 1e-9, k; assert c['box'].sd(z).min() > 0, k
            x = b.c + rng.uniform(-11, 11, (400, 2))
            if isinstance(b, Union): assert (np.array([p.inside(x) for p in b.parts]).any(0) == b.inside(x)).all(); continue
            w = z[None] - x[:, None]; a = np.arctan2(w[..., 1], w[..., 0]); wn = ((np.diff(np.c_[a, a[:, :1]], axis=1) + np.pi) % (2 * np.pi) - np.pi).sum(1)
            m = np.abs(b.sd(x)) > .02; assert ((np.abs(wn) > 3) == b.inside(x))[m].all(), k; assert np.abs(np.sqrt(((x[:, None] - z[None]) ** 2).sum(-1)).min(1) - np.abs(b.sd(x))).max() < .02, k
            ar = .5 * np.sum(z[:, 0] * np.roll(z[:, 1], -1) - z[:, 1] * np.roll(z[:, 0], -1)); assert ar > 0
    for k, c in CASES.items():                                              # each named pose really has its line where it says
        for n, (ox, oy, a) in c.get('poses', {}).items():
            j = np.arange(-60, 61) + oy; X = np.linspace(-40, 40, 160001); L = np.stack([X[None] * np.cos(a) - j[:, None] * np.sin(a), X[None] * np.sin(a) + j[:, None] * np.cos(a)], -1); d = np.array([fluid_sd(c, l[::20]) for l in L]); print(f"{k:9s} {n:10s} offset ({ox:.2f}, {oy:.4f}) turn {np.degrees(a):6.2f} deg; longest run of one line in fluid with a face within 0.3: {max(np.max(np.diff(np.flatnonzero(np.r_[True, ~((q > 0) & (q < .3)), True]))) - 1 for q in d) * .01:.2f} cells")
    x = groove_points(); assert (CASES["C3.both"]["bodies"][0].sd(x) > .05).all(); assert all((CASES["C3.both"]["bodies"][0].sd(p + (q - p) * np.linspace(0, 1, 99)[:, None]) > 0).all() for p, q in jump_segments())
    print("jump of a smooth field", find_jump(lambda x: np.sin(x))); s = CASES["C3.both"]["bodies"][0]; print("of a planted flip", find_jump(lambda x: np.sin(x) + (s.local(x)[:, :1] > 4.01) * [[1.8, 0]])); print("geometry self test ok")
