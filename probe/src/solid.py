"""solid.py: fluid as vertical prisms. The plane is cut into triangles; over each triangle the fluid is a list of layers between two planes z = a + b x + c y. Every wall is then flat and every cut exact.
Here: a tube with plane ends round a rod with a one-turn helical fin (helix), and an endless rod with a straight fin (straight)."""
import numpy as np

class Solid:
    """P: points of the plane, tri: triangles (counterclockwise). layers[t]: list of (z at the 3 corners below, above, tag below, tag above, end below is part of a large flat polygon, above); tag 0 held, 1 the body. flat: those large polygons (corners, tag). inner(point) True: an outermost upright wall there belongs to the body"""
    def __init__(s, P, tri, layers, flat=(), inner=None):
        s.P = P; s.nt = len(tri); s.tv = P[tri]; e1, e2 = s.tv[:, 1] - s.tv[:, 0], s.tv[:, 2] - s.tv[:, 0]; J = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; assert (J > 0).all(); s.area = J / 2
        s.nk = np.array([len(l) for l in layers]); K = max(1, s.nk.max()); s.lo = np.zeros((s.nt, K, 3)); s.up = np.zeros((s.nt, K, 3)); s.tl = np.zeros((s.nt, K), int); s.tu = np.zeros((s.nt, K), int); s.box = np.column_stack([s.tv.min(1), s.tv.max(1)]); s.volume = 0.
        def plane(t, z):
            b, c = np.linalg.solve(np.array([e1[t], e2[t]]), [z[1] - z[0], z[2] - z[0]]) if np.ptp(z) else (0., 0.); return z[0] - b * s.tv[t, 0, 0] - c * s.tv[t, 0, 1], b, c
        F = [facet(np.array(p, float), tag) for p, tag in flat]                                   # facets for the weight
        for t, ls in enumerate(layers):
            for k, (zl, zu, tl, tu, fl, fu) in enumerate(ls):
                s.lo[t, k], s.up[t, k] = plane(t, zl), plane(t, zu); s.tl[t, k], s.tu[t, k] = tl, tu; s.volume += s.area[t] * (np.mean(zu) - np.mean(zl))
                if not fl: F.append(facet(np.column_stack([s.tv[t][::-1], np.array(zl)[::-1]]), tl))
                if not fu: F.append(facet(np.column_stack([s.tv[t], zu]), tu))
        ed = {}
        for t in range(s.nt):
            for a in range(3): u, v = int(tri[t][a]), int(tri[t][(a + 1) % 3]); ed.setdefault((min(u, v), max(u, v)), []).append((t, a))
        s.E, s.Et, W = [], [], []                                                  # inner edges; upright walls: (xa, ya, xb, yb, lower za zb, upper za zb, triangle, layer, tag), fluid to the left of a -> b
        for (u, v), l in ed.items():
            if len(l) == 2: s.E.append([*P[u], *P[v]]); s.Et.append([l[0][0], l[1][0]])
            for me, (t, a) in enumerate(l):
                a2 = (a + 1) % 3; pa, pb = s.tv[t, a], s.tv[t, a2]; other = []
                if len(l) == 2:
                    q = l[1 - me][0]; ix = [int(np.flatnonzero(tri[q] == x)[0]) for x in (tri[t][a], tri[t][a2])]; other = [(np.array(z[0])[ix], np.array(z[1])[ix]) for z in layers[q]]
                for k, (zl, zu, *_) in enumerate(layers[t]):
                    free = [(np.array(zl)[[a, a2]], np.array(zu)[[a, a2]])]
                    for ol, ou in other:
                        new = []
                        for x, y in free:
                            for g in (ou - x, ol - y, ol - x, ou - y): assert (g >= -1e-13).all() or (g <= 1e-13).all(), 'layers cross on an edge'
                            if (ou - x <= 1e-13).all() or (ol - y >= -1e-13).all(): new.append((x, y)); continue
                            if (ol - x).max() > 1e-13: new.append((x, ol))
                            if (y - ou).max() > 1e-13: new.append((ou, y))
                        free = new
                    for x, y in free: W.append((*pa, *pb, *x, *y, t, k, 1 if len(l) == 2 or (inner is not None and inner((pa + pb) / 2)) else 0))
        s.E = np.array(s.E).reshape(-1, 4); s.Et = np.array(s.Et, int).reshape(-1, 2); s.wall = np.array(W)
        for w in s.wall:
            a, b = w[:2], w[2:4]; p = [[*a, w[4]], [*b, w[5]], [*b, w[7]], [*a, w[6]]]; q = [p[0]]
            for x in p[1:]:
                if np.abs(np.subtract(x, q[-1])).max() > 1e-13: q.append(x)
            if len(q) > 2 and np.abs(np.subtract(q[-1], q[0])).max() <= 1e-13: q.pop()
            F.append(facet(np.array(q), int(w[10])))
        s.facets = F = sorted(F, key=lambda f: f[2]); E = {0: [], 1: []}; s.fp = np.cumsum([0] + [len(f[0]) for f in F])
        for p, n, tag in F:
            for i in range(len(p)):
                a, b = p[i], p[(i + 1) % len(p)]; t = b - a; L = np.linalg.norm(t); t = t / L; m = np.cross(t, n); E[tag].append([*n, n @ a, *m, m @ a, *t, t @ a, L])
        s.nheld = len(E[0]); s.W = np.array(E[0] + E[1]).T.copy()

def facet(p, tag):
    """flat polygon, counterclockwise seen from outside the fluid (its normal leaves the fluid)"""
    n = np.zeros(3)
    for i in range(1, len(p) - 1): n = n + np.cross(p[i] - p[0], p[i + 1] - p[0])
    return p, n / np.linalg.norm(n), tag

def disc_mesh(rs, th, f, centre=True, scale=1.):
    """rings of points at radii rs and angles th (closed). Returns points, triangles, and (sector, ring) of each; ring -1 the middle fan; per corner (ring point's radius, 0 or 1 along the sector)"""
    n = len(th); P = [f(0., 0.)] + [f(r * scale * np.cos(t), r * scale * np.sin(t)) for r in rs for t in th]; I = lambda j, i: 1 + j * n + i % n; T, W, V = [], [], []
    if centre:
        for i in range(n): T.append([0, I(0, i), I(0, i + 1)]); W.append((i, -1)); V.append([(0., .5), (rs[0], 0), (rs[0], 1)])
    for j in range(len(rs) - 1):
        for i in range(n):
            a, b, c, d = I(j, i), I(j + 1, i), I(j + 1, i + 1), I(j, i + 1); va, vb, vc, vd = (rs[j], 0), (rs[j + 1], 0), (rs[j + 1], 1), (rs[j], 1)
            for q, v in ((([a, b, c], [va, vb, vc]), ([a, c, d], [va, vc, vd])) if (i + j) % 2 == 0 else (([a, b, d], [va, vb, vd]), ([b, c, d], [vb, vc, vd]))): T.append(q); W.append((i, j)); V.append(v)
    return np.array(P, float), np.array(T), W, V

def helix(c, ax, ay, z0):
    """keys: rc rod, rf rim, tz upright thickness, P pitch, ex bare rod beyond the middle sheet's ends, ends fluid beyond the rod, ns sectors a turn, nr rings on the fin. End faces of the fin upright, along a radius; middle sheet z = zb + P angle / 2 pi, right-handed, from angle 0"""
    N = int(c['ns']); th = 2 * np.pi * np.arange(N) / N; d = 2 * np.pi / N; sc = np.sqrt(d / np.sin(d)); nr = int(c['nr']); fin = c.get('fin', 1); rs = list(np.linspace(c['rc'], c['rf'], nr + 1)) + [1.]; r0 = z0 + c['ends']; zb = r0 + c['ex']; r1 = zb + c['P'] + c['ex']; z1 = r1 + c['ends']
    P, T, W, V = disc_mesh(rs, th, lambda x, y: (x + ax, y + ay), True, sc); L = []
    for (i, j), v in zip(W, V):
        if j == -1: L.append([([z0] * 3, [r0] * 3, 0, 1, 1, 1), ([r1] * 3, [z1] * 3, 1, 0, 1, 1)]); continue
        if j < nr and fin: m = np.array([zb + c['P'] * (i + a) / N for r, a in v]); L.append([([z0] * 3, list(m - c['tz'] / 2), 0, 1, 1, 0), (list(m + c['tz'] / 2), [z1] * 3, 1, 0, 0, 1)]); continue
        L.append([([z0] * 3, [z1] * 3, 0, 0, 1, 1)])
    ring = lambda j: P[1 + j * N:1 + (j + 1) * N]; cap = lambda p, z, up: np.column_stack([p if up else p[::-1], np.full(N, z)]); j = len(rs) - 1; flat = [(cap(ring(j), z0, 0), 0), (cap(ring(j), z1, 1), 0), (cap(ring(0), r0, 1), 1), (cap(ring(0), r1, 0), 1)]
    s = Solid(P, T, L, flat); s.zr = (z0, z1); s.mid = np.array([ax, ay, (r0 + r1) / 2]); s.rod = (c['rc'], r0, r1); s.zmid = lambda a: zb + c['P'] * np.asarray(a) / (2 * np.pi); s.fin = fin; return s

def straight(c, f, far=1e2):
    """the endless rod with one straight sector fin, same corners as the flat front end"""
    n, al = int(c.get('npoly', 256)), c['al']; m = max(1, int(round(n * al / np.pi))); th = np.concatenate([np.linspace(-al, al, m + 1), np.linspace(al, 2 * np.pi - al, n - m + 1)[1:-1]]); d = (2 * np.pi - 2 * al) / (n - m); sc = np.sqrt(d / np.sin(d)); rs = [c['rod'], c['rim'], 1.]
    P, T, W, V = disc_mesh(rs, th, f, False, sc); L = [[] if j == 0 and i < m else [([-far] * 3, [far] * 3, 0, 0, 1, 1)] for i, j in W]; o = np.array(f(0, 0)); s = Solid(P, T, L, (), lambda p: np.hypot(*(p - o)) < .95); s.zr = (-far, far); return s
