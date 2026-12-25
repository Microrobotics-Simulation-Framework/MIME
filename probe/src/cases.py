"""cases.py: flat shapes. wall: two sealed rooms; rod: a round rod with one sector-shaped fin in a round tube (regular polygons of equal area); plate: a thin plate free in a square box"""
import numpy as np, sec
def seglist(x): return np.array(x, float).reshape(-1, 4)
def turn(phi, off): c, s = np.cos(phi), np.sin(phi); return lambda x, y: (c * x - s * y + off[0], s * x + c * y + off[1])
def grid(a, b, must, hmax, hmin=None, ratio=1.35):
    """lines from a to b through 'must', steps at most hmax, graded down to hmin at every line of 'must'"""
    p = sorted(set([a, b, *must])); out = [a]
    for l, r in zip(p, p[1:]):
        if hmin is None: out += list(np.linspace(l, r, max(1, int(np.ceil((r - l) / hmax - 1e-9))) + 1)[1:]); continue
        d, q, x = hmin, [], 0.
        while x + d < (r - l) / 2: x += d; q.append(x); d = min(d * ratio, hmax)
        q = np.array([0.] + q); w = (r - l) / 2; q = q / q[-1] * w if len(q) > 1 else np.array([0., w]); out += list(l + q[1:]) + list(r - q[::-1][1:-1]) + [r]
    return np.array(out)
def wall_geo(t, hole=0.):
    """t: thickness of the dividing wall; hole: height of a slot left at its lower end"""
    xs = [0, .3, .6, 1 - t / 2, 1 + t / 2, 1.4, 1.7, 2.]; ys = [0., .35, .65, 1.]; T = lambda x, y: 1 if .3 < x < .6 and .35 < y < .65 else 2 if 1.4 < x < 1.7 and .35 < y < .65 else -1 if abs(x - 1) < t / 2 and y > hole else 0
    if hole: ys = sorted(ys + [hole])
    return xs, ys, T
def plate_geo(l, t): a, b = 1 - l / 2, 1 + l / 2; return [0., a, b, 2.], [0., 1 - t / 2, 1 + t / 2, 2.], lambda x, y: 1 if a < x < b and abs(y - 1) < t / 2 else 0
def rect(geo, f, xs=None, ys=None):
    X, Y, T = geo; X, Y = (X if xs is None else xs), (Y if ys is None else ys); tag = np.array([[T((a + b) / 2, (c + d) / 2) for c, d in zip(Y, Y[1:])] for a, b in zip(X, X[1:])]); return sec.Fluid(X, Y, tag, f)
def rod_fluid(rod, rim, al, n, f):
    """one fin of half angle al from radius rod to rim, tube radius 1; polygon corners at the fin's sides; radii scaled so that each chord's sector keeps its area"""
    m = max(1, int(round(n * al / np.pi))); th = np.concatenate([np.linspace(-al, al, m + 1), np.linspace(al, 2 * np.pi - al, n - m + 1)[1:]]); rs = [rod, rim, 1.]; tag = np.zeros((2, len(th) - 1), int); tag[0, :m] = 1
    d = (2 * np.pi - 2 * al) / (n - m); sc = np.sqrt(d / np.sin(d))
    return sec.Fluid(rs, th, np.where(tag == 0, 0, 1), lambda r, t: f(r * sc * np.cos(t), r * sc * np.sin(t)), per=True)
def tag_rod(fl):
    """inner circle and fin are the body; the tube is held (outside of the grid beyond the last radius)"""
    r = np.hypot(*(((fl.wall[:, :2] + fl.wall[:, 2:]) / 2 - fl.mid).T)); fl.wt[:] = np.where(r > .95, -1, 1); return fl
def make(q):
    g = np.random.default_rng(int(q['seed'])); off = g.random(2) * .5; off = off if q.get('off') is None else np.array(q['off']); phi = float(g.random() * np.pi / 2) if q.get('phi') == 'r' else float(q.get('phi', 0)); k = q['kind']; h0 = q['h0']; L = int(q['L']); f = turn(phi, off); G = q.get('grade', 1.)
    if k == 'wall': fl = rect(wall_geo(q['t'], q.get('hole', 0.)), f); mo = [(1, 0), (1, 1), (2, 0), (2, 1)]; cen = f(0, 0); feat = None
    if k == 'plate':
        l, t = q['len'], q['t']; fl = rect(plate_geo(l, t), f); mo = [(1, 0), (1, 1), (1, 2), (1, 3)]; cen = f(1, 1); a, b = 1 - l / 2, 1 + l / 2; tip = [[*f(a, 1), *f(a, 1)], [*f(b, 1), *f(b, 1)]]; feat = [(seglist(tip), int(q.get('Ltip', L))), (seglist([*f(a, 1), *f(b, 1)]), int(q.get('Lface', L)))]
    if k == 'rod':
        rod, rim, al = q['rod'], q['rim'], q['al']; fl = rod_fluid(rod, rim, al, int(q.get('npoly', 256)), f); fl.mid = np.array(f(0, 0)); fl = tag_rod(fl); mo = [(1, 0), (1, 1), (1, 2), (1, 3)]; cen = f(0, 0); p = lambda r, t: f(r * np.cos(t), r * np.sin(t)); feat = [(seglist([[*p(rim, s * al)] * 2 for s in (-1, 1)]), int(q.get('Ltip', L))), (seglist([[*p(rod, s * al), *p(rim, s * al)] for s in (-1, 1)]), int(q.get('Lface', L))), (seglist([[*p(rod, a), *p(rod, a + .1)] for a in np.arange(0, 6.25, .1)]), int(q.get('Lrod', 0)))]
    base = int(q.get('Lall', 0))
    def want(k_, x, y, h):
        if k_ < base: return True
        return any(k_ < Lf and (sec.distseg(x, y, h, S) < G * h).any() for S, Lf in feat or [])
    lo = np.min([p.min(0) for p in fl.poly], 0); hi = np.max([p.max(0) for p in fl.poly], 0); org = np.floor((lo + 1e-9) / h0) * h0 - 0.; n0 = int(np.ceil((hi - org).max() / h0 + 1e-9)); cu = sec.Cuts(fl, org, h0, n0, max(L, base), want, bool(q['split'])); cu.lk = q.get('lk', h0); cu.f = f; cu.phi = phi; cu.off = off; return fl, cu, mo, cen
