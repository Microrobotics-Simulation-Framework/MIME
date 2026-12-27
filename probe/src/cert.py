"""Conjugate steps for many columns at once, with several stop rules, and an upper bound of the error that comes from a random probe column.

error energy of a column after k steps = r' inv(A) r.  Rules (tol is relative to the energy J of the answer, square root):
 u  last step's gain            (the usual estimate; a lower value of the error)
 k  last gain times the number of steps done so far (no proof: right if the slowest part has had the whole run to show itself)
 d  gains of the last 4 steps   (lower value, of the error 4 steps ago)
 c  bound: Gauss-Radau with a lower value m of the smallest eigenvalue of inv(M) A.
Lower value m: a probe column starts from a random load b whose part along ANY fixed vector y with y'My = 1 is normal with variance >= 1/C.
Its residual obeys r_k' inv(M) r_k >= (y1 b)^2 f_k(m1)^2, f_k the residual polynomial of the run, falling on (0, first Ritz value).
So every m with f_k(m)^2 delta^2 / C > r_k' inv(M) r_k is excluded, except with probability 0.8 delta."""
import numpy as np
dot = lambda u, v: np.einsum('ak,ak->k', u, v)
GRID = np.geomspace(1e-14, 1.5, 1600)


class Low:
    """running lower value of the smallest eigenvalue from the probe's own numbers"""
    def __init__(s, C, delta=1e-6): s.f = np.ones(len(GRID)); s.p = np.ones(len(GRID)); s.c = delta ** 2 / C; s.m = 0.; s.al = []; s.be = []
    def add(s, al, be, rn):
        s.al.append(al); s.be.append(be); s.f = s.f - al * GRID * s.p; s.p = s.f + be * s.p; ok = (s.f > 0) & (s.f ** 2 * s.c > rn); k = np.flatnonzero(~ok); k = k[0] if len(k) else len(GRID)
        if k: s.m = max(s.m, GRID[k - 1])
    def ritz(s): return ritz(s.al, s.be)


class Many:
    """lower value from several probes (columns cols): with chance 1 - (0.8 delta)^n at least one of them is good, and nobody knows which: take the least"""
    def __init__(s, cols, C, delta): s.L = {k: Low(C, delta) for k in cols}; s.m = 0.
    def add(s, k, al, be, rn): s.L[k].add(al, be, rn); s.m = min(l.m for l in s.L.values())


def ritz(al, be):
    al, be = np.array(al), np.array(be); d = 1 / al; d[1:] += be[:-1] / al[:-1]; e = np.sqrt(np.maximum(be[:-1], 0)) / al[:-1]; return np.linalg.eigvalsh(np.diag(d) + np.diag(e, 1) + np.diag(e, -1))


def radau(al, be, rn, m):
    """upper value of the error energy after len(al) steps"""
    if m <= 0: return np.inf
    g = 1 / m
    for a, b in zip(al, be):
        d = max(g - a, 0.); g = d / (m * d + b) if m * d + b > 0 else 0.
    return g * rn


def pcg(apply, cycle, X, R, J0, rules, most=400, probes=(), C=1., delta=.05, grow=False, scale=None):
    """X start, R its residual, J0 energy of the start; rules: list of (kind, tol) a column, kind 'n' = run as long as anyone else needs (the probe).
    grow: J counts from the zero field upwards (loads) instead of from the lift downwards. Capital kinds: measured against scale(X, columns) instead of J. Returns X, R and a dict a column."""
    n = X.shape[1]; X = X.copy(); R = R.copy(); on = np.ones(n, bool); J = np.array(J0, float); H = [dict(al=[], be=[], g=[], it=0) for _ in range(n)]; low = Many(probes, C, delta) if len(probes) else None
    Z = cycle(R); P = Z.copy(); rz = dot(R, Z)
    for k in range(n):
        if rz[k] <= 1e-28 * max(J[k], 1e-300) or rules[k][1] is None: on[k] = False
    for it in range(1, most + 1):
        a = np.flatnonzero(on)
        if not len(a) or all(k in probes for k in a): break
        Q = apply(P[:, a]); al = rz[a] / dot(P[:, a], Q); X[:, a] += al * P[:, a]; R[:, a] -= al * Q; Z = cycle(R[:, a]); rn = dot(R[:, a], Z); be = rn / rz[a]; P[:, a] = Z + be * P[:, a]; gain = al * rz[a]; J[a] += gain if grow else -gain; rz[a] = rn
        for i, k in enumerate(a): h = H[k]; h['al'].append(al[i]); h['be'].append(be[i]); h['g'].append(gain[i]); h['it'] = it
        if low:
            for i, k in enumerate(a):
                if k in probes: low.add(k, al[i], be[i], rn[i])
        E = scale(X, a) if scale else None
        for i, k in enumerate(a):
            kind, tol = rules[k]; h = H[k]; e = max(J[k], 1e-300)
            big = kind.isupper(); kind = kind.lower()
            if kind == 'n': continue
            if kind == 'u': v = gain[i]
            elif kind == 'k': v = gain[i] * it
            elif kind == 'd': v = sum(h['g'][-4:]) if it >= 4 else np.inf
            else: v = radau(h['al'], h['be'], rn[i], low.m); e = E[i] if big else J[k] if grow else J[k] - v; e = e if e > 0 else 1e-300
            if v < tol ** 2 * e or rn[i] <= 1e-26 * abs(J[k]): on[k] = False; h['est'] = float(np.sqrt(max(v, 0) / e)); h['J'] = float(J[k])
    return X, R, H, low
