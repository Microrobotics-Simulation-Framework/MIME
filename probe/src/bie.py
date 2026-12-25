"""Resistance matrix of rigid bodies in a closed 2-D Stokes box by a first-kind boundary integral equation (single layer), 16-point panels on exact lines
and arcs, product integration in the complex plane for near and self panels, panels split where the density's own tail is not small.  No lattice.
A curve is a list of segments in world coordinates: ('l', (x0, y0), (x1, y1)) or ('a', (cx, cy), r, a0, a1); bodies counter-clockwise, the outer curve too."""
import numpy as np
P = 16
T, WG = np.polynomial.legendre.leggauss(P)
LV = np.linalg.inv(np.polynomial.legendre.legvander(T, P - 1))

class Pan:
    __slots__ = ('s', 't0', 't1', 'c', 'z', 'tan', 'w', 'a', 'b', 'L')
    def __init__(p, s, t0, t1, c):
        p.s, p.t0, p.t1, p.c = s, t0, t1, c; t = t0 + (t1 - t0) * .5 * (T + 1)
        if s[0] == 'l':
            A, B = complex(*s[1]), complex(*s[2]); f = lambda t: A + (B - A) * t; p.z = f(t); p.a, p.b = f(t0), f(t1); p.tan = np.full(P, (B - A) / abs(B - A)); p.L = abs(B - A) * (t1 - t0)
        else:
            C, r, a0, a1 = complex(*s[1]), s[2], s[3], s[4]; f = lambda t: C + r * np.exp(1j * (a0 + (a1 - a0) * t)); p.z = f(t); p.a, p.b = f(t0), f(t1); g = np.sign(a1 - a0); p.tan = 1j * g * np.exp(1j * (a0 + (a1 - a0) * t)); p.L = r * abs(a1 - a0) * (t1 - t0)
        p.w = .5 * p.L * WG
    def cut(p): m = .5 * (p.t0 + p.t1); return [Pan(p.s, p.t0, m, p.c), Pan(p.s, m, p.t1, p.c)]

def near(p, z):
    """weights at targets z: log[j] = int log|z - w| l_j ds, cau[j] = int conj(z - w) / (z - w) l_j ds"""
    c, h = .5 * (p.a + p.b), .5 * (p.b - p.a); w, x = (p.z - c) / h, (z - c) / h; n = len(z)
    lo = np.log(-1 - x + 0j); j0 = np.log(1 - x + 0j) - lo; j0 = j0.real + 1j * ((j0.imag + np.pi) % (2 * np.pi) - np.pi)
    if p.s[0] == 'a':
        up = w[P // 2].imag; C, r = complex(*p.s[1]), p.s[2]; d = abs(z - C) - r; ins = d < -1e-14 * r if (p.L < np.pi * r) else None; l = (np.sign(x.imag) == np.sign(up)) & ins; j0 = np.where(l, j0 - 2j * np.pi * np.sign(up), j0)
    J = np.empty((n, P + 1), complex); J[:, 0] = j0
    for k in range(1, P + 1): J[:, k] = x * J[:, k - 1] + (1 - (-1)**k) / k
    k = np.arange(P); hi = lo + j0; I = (hi[:, None] - (-1.)**(k + 1) * lo[:, None] - J[:, 1:]) / (k + 1); V = np.linalg.inv(np.vander(w, P, increasing=True)); sd = abs(h) / (p.tan * abs(h) / h)                     # ds / dw'
    lg = ((I @ V) * sd).real + np.log(abs(h)) * p.w; C0 = (J[:, :P] @ V) * sd / abs(h) * abs(h); e = np.conj(h) / h
    return lg, -e * (np.conj(x)[:, None] - np.conj(w)[None]) * C0

def matrix(pan):
    z = np.concatenate([p.z for p in pan]); N = len(z); A1 = np.empty((N, N)); A2 = np.empty((N, N), complex)
    for i, p in enumerate(pan):
        s = slice(i * P, i * P + P); r = z[:, None] - p.z[None]; q = abs(z - .5 * (p.a + p.b)) < 2.2 * .5 * max(abs(p.b - p.a), .6 * p.L); q[s] = True; f = ~q
        A1[f, s] = -np.log(abs(r[f])) * p.w; A2[f, s] = np.conj(r[f]) / r[f] * p.w; lg, ca = near(p, z[q]); A1[q, s] = -lg; A2[q, s] = ca
        A1[:, s] += .5 * p.w
    A1 /= 4 * np.pi; A2 = np.conj(A2) / (8 * np.pi); M = np.empty((2 * N, 2 * N)); M[:N, :N] = A1 + A2.real; M[:N, N:] = A2.imag; M[N:, :N] = A2.imag; M[N:, N:] = A1 - A2.real; return M, z

def dist(p, q):
    """least distance of two panels, from their nodes and ends (coarse)"""
    a = np.r_[p.a, p.z, p.b]; b = np.r_[q.a, q.z, q.b]; return abs(a[:, None] - b).min()

def start(curves, levels=18, box_levels=5, fac=1., arc=.8, joints=False):
    """first panels: graded to corners; on a film no longer than sqrt(gap * radius) or, beside a corner or a straight end, a share of the gap"""
    pan = []; pts = []; curv = lambda s: 0. if s[0] == 'l' else np.sign(s[4] - s[3]) / s[2]
    for c, S in enumerate(curves):
        n = len(S); e = lambda s, t: (complex(*s[1]) + (complex(*s[2]) - complex(*s[1])) * t, (complex(*s[2]) - complex(*s[1])) / abs(complex(*s[2]) - complex(*s[1]))) if s[0] == 'l' else (complex(*s[1]) + s[2] * np.exp(1j * (s[3] + (s[4] - s[3]) * t)), 1j * np.sign(s[4] - s[3]) * np.exp(1j * (s[3] + (s[4] - s[3]) * t)))
        cor = [abs(np.angle(e(S[i], 0)[1] / e(S[i - 1], 1)[1])) > 1e-6 or joints and curv(S[i]) != curv(S[i - 1]) for i in range(n)]                              # corner at the start of segment i
        for i, s in enumerate(S):
            L0, L1 = cor[i], cor[(i + 1) % n]; lv = levels if c < len(curves) - 1 else box_levels; b = [0., 1.]
            if s[0] == 'a': b = list(np.linspace(0, 1, 1 + max(2 if L0 or L1 else 1, int(np.ceil(abs(s[4] - s[3]) / arc)))))
            elif L0 or L1: b = [0., .5, 1.]
            if L0: b += [b[1] * 2.**-k for k in range(1, lv + 1)]; pts += [e(s, 0)[0]]
            b = sorted(b)
            if L1: d = 1 - b[-2]; b += [1 - d * 2.**-k for k in range(1, lv + 1)]
            b = sorted(set(b)); pan += [Pan(s, u, v, c) for u, v in zip(b[:-1], b[1:])]
    # ku: curvature, positive if the solid bulges into the fluid
    for _ in range(40):                                                                         # films: a panel against another curve or segment: length at most 1.5 sqrt(gap * least radius of the two), straight against straight free
        out = []; m = 0; nod = [np.r_[p.a, p.z, p.b] for p in pan]; al = np.concatenate(nod); ow = np.repeat(np.arange(len(pan)), P + 2); cu = np.array([p.c for p in pan]); ku = np.array([(np.sign(p.s[4] - p.s[3]) / p.s[2] if p.s[0] == 'a' else 0.) * (1 if p.c < len(curves) - 1 else -1) for p in pan]); cen = np.array([.5 * (p.a + p.b) for p in pan]); hl = np.array([p.L for p in pan]) / 2
        for i, p in enumerate(pan):
            k = np.flatnonzero((cu != p.c) & (np.maximum(abs(cen - cen[i]) - 1.2 * (hl + hl[i]), 0) <= (p.L / (1.5 * fac))**2 * np.maximum(abs(ku + ku[i]), 1e-12))); k = k[np.argsort(abs(cen[k] - cen[i]))] if len(k) else k; split = False
            for j in k:
                r = 1 / max(abs(ku[i] + ku[j]), 1e-12)
                if r < 1e11:
                    d = max(dist_exact(p, pan[j]), 1e-12)
                    if p.L > fac * 1.5 * np.sqrt(d * r) and p.L > 1e-9: split = True; break
            if not split and len(pts):                                                     # near a corner of another curve
                d = [abs(nod[i] - q).min() for q in pts if abs(np.r_[pan[i].a, pan[i].b] - q).min() > 1e-13]
                if len(d) and p.L > fac * 2.5 * min(d): split = True
            if split: out += p.cut(); m += 1
            else: out.append(p)
        pan = out
        if not m: break
    return pan

def dist_exact(p, q):
    def pt(p, z):
        s = p.s
        if s[0] == 'l': A, B = p.a, p.b; t = np.clip(((z - A) * np.conj(B - A)).real / abs(B - A)**2, 0, 1); return abs(z - A - t * (B - A)).min()
        C = complex(*s[1]); m = np.exp(1j * (s[3] + (s[4] - s[3]) * .5 * (p.t0 + p.t1))); half = .5 * p.L / s[2]; a = np.angle((z - C) / m); d = np.where(abs(a) <= half, abs(abs(z - C) - s[2]), np.minimum(abs(z - p.a), abs(z - p.b))); return d.min()
    return min(pt(p, np.r_[q.a, q.z, q.b]), pt(q, np.r_[p.a, p.z, p.b]))

def solve(pan, cen):
    M, z = matrix(pan); N = len(z); w = np.concatenate([p.w for p in pan]); n = -1j * np.concatenate([p.tan for p in pan]); c = np.repeat([p.c for p in pan], P); nb = len(cen)
    for k in range(nb + 1): m = c == k; v = np.r_[n.real * m, n.imag * m]; M += np.outer(v, v * np.r_[w, w]) / np.sum(w[m])
    U = np.zeros((2 * N, 3 * nb))
    for b, q in enumerate(cen):
        m = c == b; U[:N, 3 * b] = m; U[N:, 3 * b + 1] = m; U[:N, 3 * b + 2] = -(z.imag - q[1]) * m; U[N:, 3 * b + 2] = (z.real - q[0]) * m
    from scipy.linalg import lu_factor, lu_solve
    f = lu_factor(M.copy(order='F'), overwrite_a=True); X = lu_solve(f, U); X += lu_solve(f, U - M @ X); return U.T @ (X * np.r_[w, w][:, None]), X

def resistance(curves, cen, tol=1e-7, nmax=9000, rounds=8, log=None, levels=18, fac=1.):
    """R (3 nb x 3 nb), and a record: node counts and the values of every round (their change is the stated error)"""
    pan = start(curves, levels=levels, fac=fac); H = []; Rl = None
    for it in range(rounds):
        R, X = solve(pan, cen); N = len(pan) * P; H.append((N, np.diag(R).tolist(), float(abs(R - R.T).max() / abs(R).max())))
        if log: log(it, N, np.diag(R), H[-1][2])
        f = X.reshape(2, len(pan), P, -1); co = np.einsum('kq,dpqm->dpkm', LV, f); tail = np.sqrt((co[:, :, -3:]**2).sum((0, 2))); L = np.array([p.L for p in pan]); tot = np.einsum('dpqm->pm', abs(f)) / P; tot = (tot * L[:, None]).sum(0); e = (tail * L[:, None] / tot).max(1); bad = e > tol
        if (not bad.any() and it) or it == rounds - 1: break
        if not bad.any(): bad = e > np.quantile(e, .6)                                          # one more round to have a change to read
        while (len(pan) + bad.sum()) * P > nmax and bad.any(): bad &= e > 2 * e[bad].min()
        if not bad.any(): break
        pan = [q for p, b in zip(pan, bad) for q in (p.cut() if b else [p])]
    D = 1 / np.sqrt(np.diag(R)); return R, dict(hist=H, asym=float(abs(D[:, None] * (R - R.T) * D).max()), change=(abs(np.array(H[-1][1]) / np.array(H[-2][1]) - 1)).tolist() if len(H) > 1 else None)

def two(curves, cen, nmax=8000):
    """two panel rules; the finer value, and the largest of all changes and asymmetries as its error (an entry each)"""
    n0 = len(start(curves, fac=1.)) * P
    if n0 > 9500: raise ValueError(f'too many nodes {n0}')
    R0, a = resistance(curves, cen, nmax=nmax, rounds=5); f = .6 if len(start(curves, fac=.6)) * P < nmax else .8
    R, b = resistance(curves, cen, nmax=nmax, rounds=5, fac=f, tol=1e-8); D = 1 / np.sqrt(np.diag(R)); e = np.maximum(np.maximum(abs(np.diag(R0) / np.diag(R) - 1), b['change'] or 0), np.diag(abs(D[:, None] * (R - R.T) * D)))
    return dict(R=(.5 * (R + R.T)).tolist(), err=e.tolist(), nodes=[a['hist'][-1][0], b['hist'][-1][0]], asym=b['asym'], change=b['change'], fac=f)

def circ(c, r, n=4, s=1): return [('a', c, r, s * k * 2 * np.pi / n, s * (k + 1) * 2 * np.pi / n) for k in range(n)]
def poly(V): return [('l', tuple(V[i]), tuple(V[(i + 1) % len(V)])) for i in range(len(V))]
def box(x0, x1, y0, y1): return poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
if __name__ == '__main__':
    import sys, time; np.set_printoptions(precision=12, linewidth=200); lg = lambda *a: print('  ', *a, flush=True); t = time.time()
    R, i = resistance([circ((0, 0), 1.), circ((0, 0), 2.5)], [(0, 0)], log=lg); k = 2.5; ex = 4 * np.pi / (np.log(k) - (k * k - 1) / (k * k + 1)); print('concentric', np.diag(R) / [ex, ex, 4 * np.pi * k * k / (k * k - 1)] - 1)
    for g in (.1, 1e-3):
        R, i = resistance([circ((0, 6 + g), 6.), box(-18, 18, 0, 24)], [(0, 6 + g)], log=lg); a = np.arccosh(1 + g / 6); print('plane', g, np.diag(R), R[1, 1] / (4 * np.pi / (a - np.tanh(a))) - 1, i['asym'], time.time() - t)
    R, i = resistance([poly([(-3, .05), (3, .05), (3, 4.05), (-3, 4.05)]), box(-18, 18, 0, 24)], [(0, 2.05)], log=lg); print(np.diag(R), i['asym'], i['change'], time.time() - t)
