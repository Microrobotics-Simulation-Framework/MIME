"""low.py SCENE|cube n=.. [q=3] [k=3]: lower value of the resistance of boxes in a ball room: constant force a rectangle, exact integral over it, room by the wall-corrected point force"""
import sys, os, json, math, time, resource, numpy as np, scipy.linalg as sl
from green import img, jit
@jit
def rect(p, hx, hy, K):
    """integral over |x|<hx, |y|<hy, z=0 of d_ij/r + d_i d_j/r^3 at p; order xx yy zz xy xz yz"""
    K[:] = 0; z = p[2]
    for i in range(2):
        X = (hx if i else -hx) - p[0]
        for j in range(2):
            Y = (hy if j else -hy) - p[1]; s = 1. if i == j else -1.; R = math.sqrt(X * X + Y * Y + z * z)
            lx = math.log(X + R) if X > 0 else math.log((Y * Y + z * z) / (R - X)); ly = math.log(Y + R) if Y > 0 else math.log((X * X + z * z) / (R - Y))
            t = z * math.atan2(X * Y, z * R) if z > 0 else (-z * math.atan2(X * Y, -z * R) if z < 0 else 0.)
            I = X * ly + Y * lx - t; K[0] += s * (2 * I - X * ly); K[1] += s * (2 * I - Y * lx); K[2] += s * (I + t); K[3] -= s * R; K[4] += s * z * ly; K[5] += s * z * lx
@jit
def image(x, C, E, hx, hy, a, gx, gw, st, S, O):
    """integral over the rectangle of the wall part, halved until each piece is narrower than its distance to the image of x"""
    S[:] = 0; m = x[0]**2 + x[1]**2 + x[2]**2; f = a * a / m; n = 0; st[0, 0] = 0; st[0, 1] = 0; st[0, 2] = hx; st[0, 3] = hy; n = 1; y = np.empty(3)
    while n:
        n -= 1; u, v, A, B = st[n]; d = 0.
        for i in range(3): d += (C[i] + u * E[i, 0] + v * E[i, 1] - f * x[i])**2
        r2 = A * A + B * B
        if d < 4 * r2 and n < len(st) - 3 and r2 > 1e-16:
            if A >= B: st[n] = (u - A / 2, v, A / 2, B); st[n + 1] = (u + A / 2, v, A / 2, B)
            else: st[n] = (u, v - B / 2, A, B / 2); st[n + 1] = (u, v + B / 2, A, B / 2)
            n += 2; continue
        q = 2 if d > 100 * r2 else 4; o = 0 if q == 2 else 2
        for s in range(q):
            for t in range(q):
                for i in range(3): y[i] = C[i] + (u + A * gx[o + s]) * E[i, 0] + (v + B * gx[o + t]) * E[i, 1]
                img(y, x, a, O); w = A * B * gw[o + s] * gw[o + t]
                for i in range(3):
                    for j in range(3): S[j, i] += w * O[i, j]
@jit
def fill(M, C, E, h, a, q, x1, w1, xn, wn, gx, gw):
    N = len(C); K = np.empty(6); p = np.empty(3); x = np.empty(3); st = np.empty((300, 4)); S = np.empty((3, 3)); O = np.empty((3, 3)); L = np.empty((3, 3)); T = np.empty((3, 3))
    for A in range(N):
        for B in range(A, N):
            d = 0.
            for i in range(3): d += (C[A, i] - C[B, i])**2
            r = math.sqrt(h[A, 0]**2 + h[A, 1]**2) + math.sqrt(h[B, 0]**2 + h[B, 1]**2); near = d < 4 * r * r; L[:] = 0
            for way in range(2 if near else 1):
                s, t = (A, B) if way == 0 else (B, A); X, W = (xn, wn) if near else (x1, w1)
                for i in range(len(X)):
                    for j in range(len(X)):
                        w = h[s, 0] * h[s, 1] * W[i] * W[j] * (.5 if near else 1.)
                        for c in range(3): x[c] = C[s, c] + h[s, 0] * X[i] * E[s, c, 0] + h[s, 1] * X[j] * E[s, c, 1]
                        for c in range(3): p[c] = (x[0] - C[t, 0]) * E[t, 0, c] + (x[1] - C[t, 1]) * E[t, 1, c] + (x[2] - C[t, 2]) * E[t, 2, c]
                        rect(p, h[t, 0], h[t, 1], K); T[0, 0], T[1, 1], T[2, 2], T[0, 1], T[0, 2], T[1, 2] = K[0], K[1], K[2], K[3], K[4], K[5]; T[1, 0], T[2, 0], T[2, 1] = K[3], K[4], K[5]
                        if a > 0: image(x, C[t], E[t], h[t, 0], h[t, 1], a, gx, gw, st, S, O)
                        else: S[:] = 0
                        for c in range(3):
                            for e in range(3):
                                v = S[c, e]
                                for k in range(3):
                                    for l in range(3): v += E[t, c, k] * T[k, l] * E[t, e, l]
                                if way == 0: L[c, e] += w * v
                                else: L[e, c] += w * v
            for c in range(3):
                for e in range(3): M[3 * A + c, 3 * B + e] = L[c, e]; M[3 * B + e, 3 * A + c] = L[c, e]
def seg(a, b, n, k, l=1, r=1):
    """n cells on [a, b], graded with power k to the ends marked"""
    t = np.linspace(0, 1, n + 1)
    if l and r: u = np.where(t < .5, .5 * (2 * t)**k, 1 - .5 * (2 - 2 * t)**k)
    else: u = t**k if l else 1 - (1 - t)**k
    return a + (b - a) * u
def hotline(a, b, y, lo, hi, n):
    """cells on [a, b]: n on either side of y inside the shadow [lo, hi], n // 2 outside, graded to y (power 2) and to the ends (3)"""
    lo, hi = max(lo, a), min(hi, b); e = 1e-6; o = [np.array([y])]; m = max(3, n // 2)
    if lo < y - e: o = [seg(lo, y, n, 2, 0, 1)[:-1]] + o
    if lo > a + e: o = [seg(a, min(lo, y), m, 3)[:-1]] + o
    if hi > y + e: o.append(seg(y, hi, n, 2, 1, 0)[1:])
    if hi < b - e: o.append(seg(max(hi, y), b, m, 3)[1:])
    return np.concatenate(o)
def grid(b, n, k, hot=None, far=0, sh=None):
    c, H, R = np.array(b['c']), np.array(b['half']), np.array(b['R']); o = []; big = H.max()
    for d in range(3):
        i, j = (d + 1) % 3, (d + 2) % 3
        for s in (-1, 1):
            F = np.column_stack([R[:, i], R[:, j], R[:, d]]); g = []; y = None if hot is None else (hot - c) @ R; on = y is not None and s * y[d] > H[d] - 1e-9 and abs(y[i]) < H[i] and abs(y[j]) < H[j]
            for e in (i, j):
                m = 2 * max(2, int(round((n / 2 if far else n) * (1 if H[e] > .3 * big else .5))))
                g.append(hotline(-H[e], H[e], y[e], sh[0][e], sh[1][e], n) if on else seg(-H[e], H[e], m, k))
            for u0, u1 in zip(g[0], g[0][1:]):
                for v0, v1 in zip(g[1], g[1][1:]): o.append((c + s * H[d] * R[:, d] + .5 * (u0 + u1) * R[:, i] + .5 * (v0 + v1) * R[:, j], F, (.5 * (u1 - u0), .5 * (v1 - v0)), s * R[:, d]))
    return o
def main():
    nm = sys.argv[1]; kw = dict(v.split('=') for v in sys.argv[2:]); k = float(kw.get('k', 3)); q = int(kw.get('q', 2)); qn = int(kw.get('qn', 4)); t0 = time.time()
    if nm == 'cube': c = dict(bodies=[dict(centre=[0, 0, 0], length=1., parts=[dict(c=[0, 0, 0], half=[1., 1, 1], R=np.eye(3).tolist())])], moving=0, loads={i: np.eye(6)[i].tolist() for i in range(6)}); a = 0.; o = np.zeros(3)
    else: c = json.load(open('poses.json'))[nm]; a = c['cavity']['r']; o = np.array(c['cavity']['c'])
    for n in [int(v) for v in kw['n'].split(',')]:
        G, who = [], []
        for i, b in enumerate(c['bodies']):
            p = b['parts'][0]; mv = i == c['moving']; hot = None
            if not mv: pm = c['bodies'][c['moving']]['parts'][0]; V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * pm['half'] @ np.array(pm['R']).T + pm['c']; Y = (V - p['c']) @ np.array(p['R']); H = np.array(p['half']); D = np.linalg.norm(np.maximum(abs(Y) - H, 0), axis=1); j = np.argmin(D); sh = Y.min(0), Y.max(0); hot = np.array(p['c']) + np.array(p['R']) @ np.clip(Y[j], -H, H); print('hot gap', D[j])
            g = grid(p, n, k, hot, not mv, None if mv else sh); G += g; who += [i] * len(g)
        C = np.array([g[0] for g in G]) - o; E = np.array([g[1] for g in G]); h = np.array([g[2] for g in G]); nn = np.array([g[3] for g in G]); who = np.array(who); N = len(C); print(nm, 'n', n, 'cells', N, flush=True); M = np.empty((3 * N, 3 * N), order='F')
        L = np.polynomial.legendre.leggauss; x1, w1 = L(q); xn, wn = L(qn); gx = np.concatenate([L(2)[0], L(4)[0]]); gw = np.concatenate([L(2)[1], L(4)[1]]); fill(M, C, E, h, a, q, x1, w1, xn, wn, gx, gw); tf = time.time() - t0; ar = 4 * h[:, 0] * h[:, 1]; dg = np.diag(M).copy()
        for i in set(who): f = np.where(who == i, 1., 0)[:, None] * nn * ar[:, None]; z = f.ravel() / np.linalg.norm(f); w = np.nonzero(z)[0]; y = (np.where(who == i, 1., 0)[:, None] * nn).ravel(); res = np.linalg.norm(M @ y) / np.linalg.norm(M @ np.abs(y)); print('constant pressure makes %.1e' % res); ix = slice(w[0], w[-1] + 1); M[ix, ix] += np.outer(z[ix], z[ix]) * dg.max()
        b = c['bodies'][c['moving']]; Ld = np.array([np.array(v)[6 * c['moving']:6 * c['moving'] + 6] for v in c['loads'].values()]); r = (C + o - b['centre']) / b['length']; U = np.zeros((3 * N, 6)); mv = who == c['moving']
        for j, v in enumerate(Ld): U[:, j] = ((v[:3] + np.cross(v[3:], r)) * ar[:, None] * mv[:, None]).ravel()
        s = 1 / np.sqrt(np.diag(M)); M *= s[:, None]; M *= s[None]
        pd = 1
        try: ch = sl.cho_factor(M, lower=True, overwrite_a=True, check_finite=False); g = sl.cho_solve(ch, U * s[:, None])
        except sl.LinAlgError:
            pd = 0; print('not positive: the point rule spoils the energy; solved all the same, no strict lower value', flush=True); M[:] = 0; fill(M, C, E, h, a, q, x1, w1, xn, wn, gx, gw)
            for i in set(who): z = (np.where(who == i, 1., 0)[:, None] * nn * ar[:, None]).ravel(); z /= np.linalg.norm(z); w = np.nonzero(z)[0]; ix = slice(w[0], w[-1] + 1); M[ix, ix] += np.outer(z[ix], z[ix]) * dg.max()
            M *= s[:, None]; M *= s[None]; ch = sl.lu_factor(M, overwrite_a=True, check_finite=False); g = sl.lu_solve(ch, U * s[:, None])
        R = 8 * math.pi * (U * s[:, None]).T @ g; F = np.diag(R)
        os.makedirs('out', exist_ok=True); json.dump(dict(case=nm, positive=pd, n=n, cells=N, F=F.tolist(), R=R.tolist(), kw=kw, seconds=time.time() - t0), open('out/low_%s_%d%s.json' % (nm, n, kw.get('tag', '')), 'w')); print('LOW', nm, n, 'positive' if pd else 'NOT positive', np.round(F, 4).tolist(), 'fill %.0f all %.0f s peak %.2f GiB' % (tf, time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True); del M, ch
if __name__ == '__main__': main()
