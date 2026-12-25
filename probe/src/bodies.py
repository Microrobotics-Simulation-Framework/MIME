"""Closed meshes of quadratic triangles (corners and edge mid points on the wall), body frame."""
import numpy as np


class Mesh:
    def __init__(self):
        self.key = {}
        self.pts = []
        self.tris = []

    def node(self, p):
        k = (float(p[0]) + 0.0, float(p[1]) + 0.0, float(p[2]) + 0.0)
        if k not in self.key:
            self.key[k] = len(self.pts)
            self.pts.append(k)
        return self.key[k]

    def tri(self, c0, c1, c2, m01, m12, m20):
        i = [self.node(p) for p in (c0, c1, c2, m01, m12, m20)]
        if i[0] == i[1] or i[1] == i[2] or i[0] == i[2]:
            return
        self.tris.append(i)

    def done(self):
        nodes = np.array(self.pts)
        tris = np.array(self.tris)
        if volume(nodes, tris) < 0:
            tris = tris[:, [0, 2, 1, 5, 4, 3]]
        check(tris)
        return nodes, tris


def check(tris):
    e = {}
    for t in tris:
        for (i, j, m) in ((t[0], t[1], t[3]), (t[1], t[2], t[4]), (t[2], t[0], t[5])):
            assert (i, j) not in e, "edge used twice the same way"
            e[(i, j)] = m
    for (i, j), m in e.items():
        assert e.get((j, i)) == m, "open or mismatched edge"


def volume(nodes, tris):
    """exact (degree 6 rule on polynomials of degree 6) volume by z n_z."""
    # 12-point Dunavant rule, degree 6
    a1, a2 = 0.063089014491502, 0.249286745170910
    b1, b2 = 0.873821971016996, 0.501426509658179
    w1, w2, w3 = 0.050844906370207, 0.116786275726379, 0.082851075618374
    p, q, r_ = 0.053145049844817, 0.310352451033785, 0.636502499121399
    pts = [(a1, a1, w1), (b1, a1, w1), (a1, b1, w1), (a2, a2, w2), (b2, a2, w2), (a2, b2, w2),
           (p, q, w3), (q, p, w3), (p, r_, w3), (r_, p, w3), (q, r_, w3), (r_, q, w3)]
    P = nodes[tris]
    D = P[:, 1:] - P[:, :1]
    a = 4 * D[:, 2] - D[:, 0]; b = 4 * D[:, 4] - D[:, 1]; c = 2 * D[:, 0] - 4 * D[:, 2]
    d = 4 * (D[:, 3] - D[:, 2] - D[:, 4]); e = 2 * D[:, 1] - 4 * D[:, 4]
    tot = 0.0
    for (u, v, w) in pts:
        R = P[:, 0] + a * u + b * v + c * u * u + d * u * v + e * v * v
        N = np.cross(a + 2 * c * u + d * v, b + d * u + 2 * e * v)
        tot += w / 2 * (R * N).sum() / 3
    return tot


def cs(j, n):
    """cos, sin of 2 pi j / n with exact quarter turns (n a multiple of 4)."""
    q = n // 4
    k, r = divmod(j % n, q)
    c, s = (1.0, 0.0) if r == 0 else (np.cos(2 * np.pi * r / n), np.sin(2 * np.pi * r / n))
    return [(c, s), (-s, c), (-c, -s), (s, -c)][k]


def grid(P, na, nb, per_a=False):
    """P(i, j) on fine indices i in 0..2na, j in 0..2nb (periodic in j)."""
    M = Mesh()
    fa, fb = 2 * na, 2 * nb
    def Q(i, j):
        return P(i % fa if per_a else i, j % fb)
    for i in range(0, fa, 2):
        for j in range(0, fb, 2):
            lo_c = Q(i, j) == Q(i, j + 2)          # row i collapsed to a point
            hi_c = Q(i + 2, j) == Q(i + 2, j + 2)
            M.tri(Q(i, j), Q(i + 2, j), Q(i + 2, j + 2), Q(i + 1, j), Q(i + 2, j + 1), Q(i + 1, j + 2) if lo_c else Q(i + 1, j + 1))
            M.tri(Q(i, j), Q(i + 2, j + 2), Q(i, j + 2), Q(i + 1, j) if hi_c else Q(i + 1, j + 1), Q(i + 1, j + 2), Q(i, j + 1))
    return M.done()


def revolve(prof, na, nb, per_a=False):
    def P(i, j):
        r, z = prof(i)
        c, s = cs(j, 2 * nb)
        return (r * c, r * s, z)
    return grid(P, na, nb, per_a)


def cylinder(R=1.5, H=1.5, n1=2, n2=4, nb=8):
    na = 2 * n1 + n2
    def prof(i):
        if i <= 2 * n1:
            return (R * i / (2 * n1), -H)
        if i <= 2 * (n1 + n2):
            return (R, -H + 2 * H * (i - 2 * n1) / (2 * n2))
        return (R * (2 * na - i) / (2 * n1), H)
    return revolve(prof, na, nb)


def capsule(R=1.4, H=1.5, n1=4, n2=4, nb=8):
    na = 2 * n1 + n2
    def prof(i):
        if i == 0:
            return (0.0, -H - R)
        if i == 2 * na:
            return (0.0, H + R)
        if i < 2 * n1:
            c, s = cs(2 * n1 - i, 8 * n1)
            return (R * c, -H - R * s)
        if i <= 2 * (n1 + n2):
            return (R, -H + 2 * H * (i - 2 * n1) / (2 * n2))
        c, s = cs(i - 2 * (n1 + n2), 8 * n1)
        return (R * c, H + R * s)
    return revolve(prof, na, nb)


def ballrev(R=2.5, n1=4, nb=8):
    na = 2 * n1
    def prof(i):
        if i == 0:
            return (0.0, -R)
        if i == 2 * na:
            return (0.0, R)
        c, s = cs(i - 2 * n1, 8 * n1)
        return (R * c, R * s)
    return revolve(prof, na, nb)


def torus(R0=2.6, r0=1.1, na=8, nb=12):
    def prof(i):
        c, s = cs(i, 2 * na)
        return (R0 + r0 * c, r0 * s)
    return revolve(prof, na, nb, per_a=True)


def ribbon(rho=1.6, w=1.2, th=0.25, turns=0.75, pitch=3.0, ns=12, nw=2):
    """a fin swept by a screw motion: helicoid sides, sharp edges, flat ends."""
    per = []
    for k in range(2 * nw + 1):
        per.append((-w / 2 + w * k / (2 * nw), -th / 2))
    per.append((w / 2, 0.0))
    for k in range(2 * nw + 1):
        per.append((w / 2 - w * k / (2 * nw), th / 2))
    per.append((-w / 2, 0.0))
    nbf = len(per)
    na = ns + 2
    def P(i, j):
        p, q = per[j % nbf]
        if i <= 2:
            f = i / 2; si = 0
        elif i >= 2 * na - 2:
            f = (2 * na - i) / 2; si = 2 * ns
        else:
            f = 1.0; si = i - 2
        th_ = 2 * np.pi * turns * si / (2 * ns)
        z = pitch * turns * (si / (2 * ns) - 0.5)
        rr = rho + f * p
        return (rr * np.cos(th_), rr * np.sin(th_), z + f * q)
    return grid(P, na, nbf // 2)


def barrel(H=1.5, n1=2, n2=3):
    """prism over |x| <= 1.5 - y^2 / 2, |y| <= 1.5: its sides ARE quadratic (the replaced body is exact),
    and the apex lines x = +-1.5 are patch edges where the side is exactly tangent to a plane."""
    loop = [(1.5 - 0.5 * y * y, y) for y in [-1.5 + 3.0 * k / 8 for k in range(8)]]
    loop += [(0.375, 1.5), (0.0, 1.5)]
    loop += [(-(1.5 - 0.5 * y * y), y) for y in [1.5 - 3.0 * k / 8 for k in range(8)]]
    loop += [(-0.375, -1.5), (0.0, -1.5)]
    na = 2 * n1 + n2
    def P(i, j):
        x, y = loop[j]
        if i <= 2 * n1:
            f, z = i / (2 * n1), -H
        elif i <= 2 * (n1 + n2):
            f, z = 1.0, -H + 2 * H * (i - 2 * n1) / (2 * n2)
        else:
            f, z = (2 * na - i) / (2 * n1), H
        return (f * x, f * y, z)
    return grid(P, na, len(loop) // 2)


def box(L=(3.0, 2.0, 1.0)):
    M = Mesh()
    h = np.array(L) / 2
    def face(p0, p1, p2, p3):
        p0, p1, p2, p3 = map(np.array, (p0, p1, p2, p3))
        M.tri(p0, p1, p2, (p0 + p1) / 2, (p1 + p2) / 2, (p0 + p2) / 2)
        M.tri(p0, p2, p3, (p0 + p2) / 2, (p2 + p3) / 2, (p0 + p3) / 2)
    for ax in range(3):
        for sg in (-1, 1):
            o = [0, 0, 0]; o[ax] = sg * h[ax]
            u = [0, 0, 0]; u[(ax + 1) % 3] = h[(ax + 1) % 3]
            v = [0, 0, 0]; v[(ax + 2) % 3] = h[(ax + 2) % 3]
            o, u, v = map(np.array, (o, u, v))
            if sg > 0:
                face(o - u - v, o + u - v, o + u + v, o - u + v)
            else:
                face(o - u - v, o - u + v, o + u + v, o + u - v)
    return M.done()


def ico(level, R=2.5, stretch=None, proj=False):
    """icosahedron refined 'level' times; corners and mid points pushed onto the sphere
    (or onto a body given by stretch(point on unit sphere))."""
    f = (1 + 5 ** 0.5) / 2
    V = [(-1, f, 0), (1, f, 0), (-1, -f, 0), (1, -f, 0), (0, -1, f), (0, 1, f), (0, -1, -f), (0, 1, -f),
         (f, 0, -1), (f, 0, 1), (-f, 0, -1), (-f, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    T = [[np.array(V[i], float) for i in t] for t in F]
    for _ in range(level):
        T2 = []
        for (p, q, r) in T:
            a, b, c = (p + q) / 2, (q + r) / 2, (r + p) / 2
            if proj:
                p, q, r, a, b, c = [x / np.sqrt((x * x).sum()) for x in (p, q, r, a, b, c)]
            T2 += [[p, a, c], [a, q, b], [c, b, r], [a, b, c]]
        T = T2
    def S(p):
        p = p / np.sqrt((p * p).sum())
        return R * p if stretch is None else stretch(p)
    M = Mesh()
    for (p, q, r) in T:
        M.tri(S(p), S(q), S(r), S((p + q) / 2), S((q + r) / 2), S((r + p) / 2))
    return M.done()


def make(name):
    if name.startswith("ball") and not name.endswith("p"):
        return ico({"ball80": 1, "ball320": 2, "ball1280": 3, "ball5120": 4}[name])
    if name.endswith("p"):
        return ico({"ball320p": 2, "ball1280p": 3, "ball5120p": 4}[name], proj=True)
    if name == "capsA":
        return capsule(R=1.5, H=1.5)
    if name == "torusA":
        return torus(R0=2.5, r0=1.0)
    if name == "ellip320" or name == "ellip1280":
        ax = np.array([3.1, 2.2, 1.6])
        return ico(2 if name == "ellip320" else 3, stretch=lambda p: ax * p)
    return {"cyl": lambda: cylinder(), "cylf": lambda: cylinder(n1=3, n2=6, nb=16), "caps": lambda: capsule(),
            "capsf": lambda: capsule(n1=6, n2=6, nb=16), "brev": lambda: ballrev(),
            "torus": lambda: torus(), "torusf": lambda: torus(na=12, nb=24), "ribbon": lambda: ribbon(), "barrel": lambda: barrel(), "box": lambda: box()}[name]()


def inside(name, P):
    """the TRUE body (not the replaced one), points in the body frame; None if not coded."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    if name.startswith("ball") or name == "brev":
        return x * x + y * y + z * z < 2.5 ** 2
    if name in ("cyl", "cylf"):
        return (x * x + y * y < 1.5 ** 2) & (abs(z) < 1.5)
    if name in ("caps", "capsf", "capsA"):
        R = 1.5 if name == "capsA" else 1.4
        zz = np.maximum(abs(z) - 1.5, 0.0)
        return x * x + y * y + zz * zz < R * R
    if name in ("torus", "torusf", "torusA"):
        R0, r0 = (2.5, 1.0) if name == "torusA" else (2.6, 1.1)
        return (np.sqrt(x * x + y * y) - R0) ** 2 + z * z < r0 * r0
    if name == "barrel":
        return (abs(x) < 1.5 - 0.5 * y * y) & (abs(y) < 1.5) & (abs(z) < 1.5)
    if name == "box":
        return (abs(x) < 1.5) & (abs(y) < 1.0) & (abs(z) < 0.5)
    return None
