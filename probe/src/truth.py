"""truth.py: rooms and net flows by own means. Grid cells wholly inside one convex part (all eight corners) or wholly outside the vessel are closed, all others count as open;
a flood through open cells that stays off the window's border proves a room sealed. Net flow: rays along three axes of a frame of our own, ends of wet pieces in the flooded cells."""
import numpy as np
from scipy import ndimage, stats


def clip(p, o, d):
    """interval of the lines o + t d (n,3), (3,) inside a part"""
    n = len(o)
    if p[0] == 'box':
        y, e = (o - p[1]) @ p[3], d @ p[3]
        lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
        for k in range(3):
            with np.errstate(divide='ignore', invalid='ignore'):
                u, v = (-p[2][k] - y[:, k]) / e[k], (p[2][k] - y[:, k]) / e[k]
            if abs(e[k]) < 1e-14:
                bad = abs(y[:, k]) >= p[2][k]
                lo = np.where(bad, np.inf, lo)
                continue
            lo, hi = np.maximum(lo, np.minimum(u, v)), np.minimum(hi, np.maximum(u, v))
    elif p[0] == 'ell':
        y, e = (o - p[1]) @ p[3] / p[2], d @ p[3] / p[2]
        A, B, C = e @ e, y @ e, (y * y).sum(1) - 1
        D = B * B - A * C
        s = np.sqrt(np.maximum(D, 0))
        lo, hi = np.where(D > 0, (-B - s) / A, np.inf), np.where(D > 0, (-B + s) / A, -np.inf)
    else:
        a, b, r = p[1:]
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
        for c in (a, b):
            l, h = clip(('ell', c, np.full(3, r), np.eye(3)), o, d)
            lo, hi = np.minimum(lo, l), np.maximum(hi, h)
        w, ax, e = (o - a) - ((o - a) @ u)[:, None] * u, (o - a) @ u, d @ u
        dp = d - e * u
        A, B, C = dp @ dp, w @ dp, (w * w).sum(1) - r * r
        if A > 1e-28:
            D = B * B - A * C
            s = np.sqrt(np.maximum(D, 0))
            l, h = np.where(D > 0, (-B - s) / A, np.inf), np.where(D > 0, (-B + s) / A, -np.inf)
        else:
            l, h = np.where(C < 0, -np.inf, np.inf), np.where(C < 0, np.inf, -np.inf)
        if abs(e) > 1e-14:
            z = np.stack([-ax / e, (L - ax) / e])
            l, h = np.maximum(l, z.min(0)), np.minimum(h, z.max(0))
        else:
            l = np.where((ax < 0) | (ax > L), np.inf, l)
        ok = h > l
        lo, hi = np.where(ok, np.minimum(lo, l), lo), np.where(ok, np.maximum(hi, h), hi)
    bad = ~(hi > lo)
    return np.where(bad, np.inf, lo), np.where(bad, -np.inf, hi)


def inside(p, X):
    if p[0] == 'box':
        return (abs((X - p[1]) @ p[3]) < p[2]).all(-1)
    if p[0] == 'ell':
        return ((((X - p[1]) @ p[3]) / p[2])**2).sum(-1) < 1
    a, b, r = p[1:]
    t = np.clip((X - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return ((X - a - t[..., None] * (b - a))**2).sum(-1) < r * r


def out_by(p, X):
    """a number not above the distance from X to the vessel's inside"""
    y = (X - p[1]) @ p[3]
    if p[0] == 'box':
        return np.sqrt((np.maximum(abs(y) - p[2], 0)**2).sum(-1))
    return (np.sqrt(((y / p[2])**2).sum(-1)) - 1) * p[2].min()


def wet_path(c, P):
    """is every segment of the polyline P strictly inside the vessel and off every part? least clear stretch not needed: exact clipping"""
    P = np.asarray(P, float)
    if not inside(c['vessel'], P).all():
        return False
    for u, v in zip(P[:-1], P[1:]):
        for b in c['bodies']:
            for p in b:
                lo, hi = clip(p, u[None], v - u)
                if lo[0] < 1 and hi[0] > 0:
                    return False
    return True


def rooms(c, n=150, rays=400, seed=0):
    """rooms that hold the seeds: sealed or not, net flow (bodies, 6), the bodies at their walls, volume"""
    r = np.random.default_rng((77, seed))
    F = np.linalg.qr(r.standard_normal((3, 3)))[0]
    H = c['half'] * (1. if c['through'] else np.sqrt(3)) * 1.0
    if c['vessel'][0] == 'box' and c['through']:
        F, H = c['vessel'][3] @ np.linalg.qr(np.eye(3) + .15 * r.standard_normal((3, 3)))[0], c['vessel'][2].max() * 1.5
    s = 2 * H / n
    o = c['mid'] - H * F.sum(1)
    x = np.arange(n + 1) * s
    dead = np.zeros((n, n, n), bool)
    par = [p for b in c['bodies'] for p in b]
    own = [j for j, b in enumerate(c['bodies']) for _ in b]
    last = [None] * len(par)
    for i in range(n + 1):
        X = o + x[i] * F[:, 0] + x[:, None, None] * F[:, 1] + x[None, :, None] * F[:, 2]
        for k, p in enumerate(par):
            q = inside(p, X)
            q = q[1:, 1:] & q[1:, :-1] & q[:-1, 1:] & q[:-1, :-1]
            if i:
                dead[i - 1] |= q & last[k]
            last[k] = q
        if i:
            m = X[:-1, :-1] + .5 * s * (F[:, 1] + F[:, 2]) - .5 * s * F[:, 0]
            dead[i - 1] |= out_by(c['vessel'], m) > s * np.sqrt(3) / 2
    lab, _ = ndimage.label(~dead)
    out = []
    for z in c['seeds']:
        I = tuple(np.floor((z - o) @ F / s).astype(int))
        l = lab[I]
        assert l > 0, 'seed in a body'
        full = lab == l
        brd = full[0].any() | full[-1].any() | full[:, 0].any() | full[:, -1].any() | full[:, :, 0].any() | full[:, :, -1].any()
        out.append(dict(label=int(l), sealed=bool(not brd)))
        out[-1].update(net=np.zeros((len(c['bodies']), 6)), size=np.zeros((len(c['bodies']), 6)), near=set(), vol=0.)
    if len({q['label'] for q in out}) < len(out):                   # two rooms in one flood: the grid did not part them
        for q in out:
            q['sealed'] = False
    u = (stats.qmc.Sobol(2, seed=int(seed)).random(2**int(np.ceil(np.log2(rays * rays)))))
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        for z in out:               # rays over the box of this room only
            if not z['sealed']:
                continue
            J = np.nonzero((lab == z['label']).any(k))
            axs = [i for i in range(3) if i != k]
            lo = {axs[0]: J[0].min(), axs[1]: J[1].min()}
            hi = {axs[0]: J[0].max() + 1, axs[1]: J[1].max() + 1}
            ua, ub = lo[a] + (hi[a] - lo[a]) * u[:, 0], lo[b] + (hi[b] - lo[b]) * u[:, 1]
            w = (hi[a] - lo[a]) * (hi[b] - lo[b]) * s * s / len(u)
            O = o + s * (ua[:, None] * F[:, a] + ub[:, None] * F[:, b])
            d = F[:, k]
            iv = [clip(p, O, d) for p in par]
            V0, V1 = clip(c['vessel'], O, d)
            L = np.stack([q[0] for q in iv], 1)
            U = np.stack([q[1] for q in iv], 1)
            E = np.concatenate([V0[:, None], U], 1)                 # starts of wet pieces: vessel in, part ends
            for m in range(E.shape[1]):
                t0 = E[:, m]
                ok = np.isfinite(t0) & (t0 >= V0) & (t0 < V1)
                if m:
                    e = np.isfinite(L) & (L < t0[:, None] - 1e-11) & (U > t0[:, None] + 1e-11)
                    e[:, m - 1] = False
                    ok &= ~e.any(1)
                    same = (abs(U - t0[:, None]) <= 1e-11) & (np.arange(U.shape[1]) < m - 1)
                    ok &= ~same.any(1)
                else:
                    ok &= ~((L < t0[:, None]) & (U > t0[:, None])).any(1)
                i = np.flatnonzero(ok)
                if not len(i):
                    continue
                N = np.where(L[i] >= t0[i, None], L[i], np.inf)
                j1 = N.argmin(1)
                t1 = np.minimum(N[np.arange(len(i)), j1], V1[i])
                e1 = np.where(N[np.arange(len(i)), j1] < V1[i], j1, -1)
                g = t1 > t0[i]
                i, t1, e1, t = i[g], t1[g], e1[g], t0[i[g]]
                q = np.empty((len(i), 3), int)
                q[:, k], q[:, a], q[:, b] = np.floor(.5 * (t + t1) / s), np.floor(ua[i]), np.floor(ub[i])
                q = np.clip(q, 0, n - 1)
                g = lab[q[:, 0], q[:, 1], q[:, 2]] == z['label']
                i, t, t1, e1 = i[g], t[g], t1[g], e1[g]
                z['vol'] += w * (t1 - t).sum() / 3
                for part, tt, sg in ((np.full(len(i), m - 1), t, -1.), (e1, t1, 1.)):
                    for p in np.unique(part[part >= 0]) if len(part) else ():
                        h = part == p
                        j = own[p]
                        X = O[i[h]] + tt[h][:, None] * d
                        x_ = (X - c['centre'][j]) / c['length'][j]
                        v = np.concatenate([np.tile(d, (len(X), 1)), np.cross(x_, d)], 1)      # (e x x).d = e.(x x d)
                        z['net'][j] += sg * w * v.sum(0)
                        z['size'][j] += w * abs(v).sum(0)
                        z['near'].add(j)
                    if (part < 0).any():
                        z['near'].add(-1)
    return out


def total(c, n=2**17, seed=0):
    """flux of all wet wall of each body, whatever the room: not nothing when a body leaves the vessel or overlaps another"""
    r = np.random.default_rng((78, seed))
    F = np.linalg.qr(r.standard_normal((3, 3)))[0]
    par = [p for b in c['bodies'] for p in b]
    own = np.array([j for j, b in enumerate(c['bodies']) for _ in b])
    H = np.linalg.norm(c['vessel'][2]) if c['vessel'][0] == 'box' else max(c['vessel'][2])
    N, S = np.zeros((len(c['bodies']), 6)), np.zeros((len(c['bodies']), 6))
    u = stats.qmc.Sobol(2, seed=seed).random(n)
    big = H
    for jb in range(len(c['bodies'])):                               # rays over a ball round this body, or the vessel if that is smaller
        Q = np.concatenate([[p[1] - p[3], p[1] + p[3], p[2] - p[3], p[2] + p[3]] if p[0] == 'cap' else [p[1] - np.linalg.norm(p[2]), p[1] + np.linalg.norm(p[2])] if p[0] == 'box' else [p[1] - max(p[2]), p[1] + max(p[2])] for p in c['bodies'][jb]])
        mid, H = .5 * (Q.min(0) + Q.max(0)), .5 * np.linalg.norm(Q.max(0) - Q.min(0))
        if H > big:
            mid, H = c['vessel'][1], big
        for k in range(3):
            O = mid + H * ((2 * u[:, :1] - 1) * F[:, (k + 1) % 3] + (2 * u[:, 1:] - 1) * F[:, (k + 2) % 3])
            d, w = F[:, k], 4 * H * H / n
            V0, V1 = clip(c['vessel'], O, d)
            iv = [clip(p, O, d) for p in par]
            L, U = (np.stack([q[m] for q in iv], 1) for m in (0, 1))
            for m, T in enumerate((L, U)):
                for i in np.flatnonzero(own == jb):
                    t = T[:, i]
                    cov = (L < t[:, None] - 1e-11) & (U > t[:, None] + 1e-11)
                    cov[:, :i] |= abs(T[:, :i] - t[:, None]) <= 1e-11     # faces of two parts in one plane count once
                    cov[:, i] = False
                    ok = np.isfinite(t) & (t > V0) & (t < V1) & ~cov.any(1)
                    X = O[ok] + t[ok][:, None] * d
                    j = own[i]
                    v = np.concatenate([np.tile(d, (len(X), 1)), np.cross((X - c['centre'][j]) / c['length'][j], d)], 1)
                    N[j] += (1 if m == 0 else -1) * w * v.sum(0)
                    S[j] += w * abs(v).sum(0)
    return N, S
