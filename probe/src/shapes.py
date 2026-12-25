"""Outlines (counter-clockwise), body meshes, and one smooth start field for all codes."""
import numpy as np
def outline(kind, H, a=1., b=1., w=.5, k=None):
    """points on the true outline, spacing about H; corners are points. a, b: half sizes; L shape: leg a, width w * a, taken about its centroid"""
    if kind in ('disc', 'ell'):
        b = a if kind == 'disc' else b; t = np.linspace(0, 2 * np.pi, 20001); s = np.r_[0, np.cumsum(np.hypot(np.diff(a * np.cos(t)), np.diff(b * np.sin(t))))]; n = max(8, int(round(s[-1] / H))); q = np.interp(np.arange(n) / n * s[-1], s, t); return np.stack([a * np.cos(q), b * np.sin(q)], 1)
    if kind == 'rod': C = np.array([[-a, -b], [a, -b], [a, b], [-a, b]], float)
    if kind == 'strip': j = w; C = np.array([[-a, -b], [-j, -b], [j, -b], [a, -b], [a, b], [j, b], [-j, b], [-a, b]], float)          # stiff, soft, stiff
    if kind == 'cross': d = w * a; C = np.array([[d, -a], [d, -d], [a, -d], [a, d], [d, d], [d, a], [-d, a], [-d, d], [-a, d], [-a, -d], [-d, -d], [-d, -a]], float)
    if kind == 'L': d = w * a; c = (a * a + a * d - d * d) / (2 * (2 * a - d)); C = np.array([[0, 0], [a, 0], [a, d], [d, d], [d, a], [0, a]], float) - c
    P = []
    for p, q in zip(C, np.roll(C, -1, 0)):
        n = max(1, int(round(np.hypot(*(q - p)) / H))); g = np.arange(n) / n
        if k: g = .5 * (1 + np.sign(2 * g - 1) * (1 - (1 - abs(2 * g - 1)) ** k))          # finer towards the corners
        P.append(p + g[:, None] * (q - p))
    return np.concatenate(P)
def turn(P, t): c, s = np.cos(t), np.sin(t); return P @ np.array([[c, s], [-s, c]])
def cuts(P, H, w, b):
    """the two inner lines of a strip: new points and pairs of numbers (outline points of P first)"""
    X, S = [], []; o = len(P)
    for x in (-w, w):
        i, j = [int(np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - y))) for y in (-b, b)]; m = max(1, int(round(2 * b / H))); X.append(np.stack([np.full(m - 1, x), -b + 2 * b * np.arange(1, m) / m], 1)); k = [i, *range(o, o + m - 1), j]; o += m - 1; S += list(zip(k[:-1], k[1:]))
    return np.concatenate(X), np.array(S)
def body_mesh(P, H, cut=None):
    """triangles inside the polygon P without new points on it -> X, T, boundary"""
    import triangle; n = len(P); s = np.stack([np.arange(n), (np.arange(n) + 1) % n], 1); Q = P if cut is None else np.concatenate([P, cut[0]]); s = s if cut is None else np.concatenate([s, cut[1]]); r = triangle.triangulate(dict(vertices=Q, segments=s), 'pq28YYa%.8f' % (.5 * H * H)); X, T = r['vertices'], r['triangles'].astype(np.int64); u = np.unique(T); assert len(u) == len(X) and np.allclose(X[:n], P); return X, T, np.arange(n)
def field(bodies, e=1e-5):
    """bodies: (centre, V, W, Om, radius, width): rigid motion inside the radius, smooth to rest over the width, no volume change anywhere"""
    def psi(x):
        z = np.zeros(len(x))
        for c, V, W, Om, R, wide in bodies: r = x - np.asarray(c); d = np.maximum(np.hypot(*r.T) - R, 0); q = np.clip(d / wide, 0, 1); z += (1 - q ** 3 * (10 - 15 * q + 6 * q * q)) * (V * r[:, 1] - W * r[:, 0] - .5 * Om * (r ** 2).sum(1))
        return z
    def start(x): x = np.asarray(x); a, b = np.array([e, 0]), np.array([0, e]); return np.stack([(psi(x + b) - psi(x - b)) / 2 / e, -(psi(x + a) - psi(x - a)) / 2 / e], 1)
    return start
