"""Motion of a body through the moment a side lies on a lattice line, and the forecast of the force level from one linear solve a step."""
import sys, json, time
from sd import *

def source(f, u, s):
    """jump of the rate of the volume rows when a side passes a line: rate = speed x integral over the side of (row function x divergence at the wall).
    f, u: form and solution next to the event; returns {cell: function giving the row integrals for a given row basis}"""
    out = {}
    for b in f.B:
        for a in range(len(b.V)):
            n = b.n[a]; ax = int(abs(n[1]) > .5)
            if abs(abs(n[ax]) - 1) > 1e-9: continue
            p, q = b.V[a] + s * b.U[:2], b.V[(a + 1) % len(b.V)] + s * b.U[:2]; X = round(p[ax]); vn = b.U[:2] @ n
            if abs(p[ax] - X) > 1e-9 or abs(vn) < 1e-9: continue
            lo, hi = sorted((p[1 - ax], q[1 - ax])); cut = [lo] + [k for k in range(int(np.ceil(lo)), int(np.floor(hi)) + 1) if lo < k < hi] + [hi]
            up = 1 if b.U[ax] > 0 else -1; side = 1 if n[ax] > 0 else -1; w0 = b.V[a][ax]
            for u0, u1 in zip(cut[:-1], cut[1:]):
                # grade towards the corners
                g = np.concatenate([[0], 4.**-np.arange(8, 0, -1.), 1 - 4.**-np.arange(1, 9.), [1]]); g = u0 + (u1 - u0) * np.unique(g)
                y = np.concatenate([c + (d - c) * bo.GX for c, d in zip(g[:-1], g[1:])]); w = np.concatenate([(d - c) * bo.GW for c, d in zip(g[:-1], g[1:])])
                x = np.zeros((len(y), 2)); x[:, ax] = w0 + side * 1e-8; x[:, 1 - ax] = y       # points just off the wall at the pose of f
                m = int(np.floor(.5 * (u0 + u1))); c = [0, 0]; c[ax] = int(np.floor(x[0, ax])); c[1 - ax] = m
                _, G = f.fieldv(u, c[0], c[1], x); dv = G[:, 0, 0] + G[:, 1, 1]
                xl = x.copy(); xl[:, ax] = X
                for d, sg in ((0 if up > 0 else -1, -1.), (-1 if up > 0 else 0, 1.)):   # ahead of the line, behind it
                    k = [0, 0]; k[ax] = X + d; k[1 - ax] = m
                    out.setdefault(tuple(k), []).append((xl, sg * vn * w * dv, ax, up))
    return out
def march(N, fb, xs, form, Re, conv=True, s0=None, keep=None):
    """backward Euler through the places xs. keep: cells that exist before the event; later newborn rows and functions are left out. Returns forces and forecast"""
    kw = dict(KIND[form]); old = None; F = []; P = []; src = None; do = None; info = {}
    for k, x in enumerate(xs):
        f = SForm(N, N, fb(x), **kw); d = x - xs[k - 1] if k else 0
        if keep is not None and k and x > s0:
            for q in list(f.T):
                if q not in keep: f.T[q]['skip'] = 1
            f.box = [b for b in f.box if 'skip' not in f.T.get(b['k'], {})]
        if s0 is not None and x > s0 and src is None:
            src = source(*old, s0 - xs[k - 1]); info['src'] = float(sum(abs(w.sum()) for l in src.values() for _, w, *_ in l))
        f.assemble(re=Re / d if k else 0., old=old, conv=Re if conv and k else 0.); f.solve(); F.append(f.force[0].tolist()); info['res'] = max(info.get('res', 0), f.res)
        if src is not None:
            g = np.zeros(len(f.rw))
            for c, l in src.items():
                for xl, w, ax, up in l:
                    if (*c, 0) in f.rw:
                        q = 0                                  # mean of the row functions over the strip swept since the event
                        for z, zw in zip(bo.GX, bo.GW): y = xl.copy(); y[:, ax] += up * z * (x - s0); q = q + zw * f.pf(*c, f.T[c], y)
                        for m in range(3): g[f.rw[(*c, m)]] -= (x - s0) * (q[:, m] * w).sum()
            Fd = np.zeros(len(f.ix))
            if do is not None:          # previous difference read as a function (zero lifts: bodies' velocity put to zero for the reading)
                for (i, j), t in f.T.items():
                    y, w = f.points(i, j, do[0]); 
                    if not len(w): continue
                    ids, V, G, *_ = f.vbasis(i, j, y); U = [b.U.copy() for b in do[0].B]
                    for b in do[0].B: b.U[:] = 0
                    uo, _ = do[0].fieldv(do[1], i, j, y)
                    for b, v in zip(do[0].B, U): b.U[:] = v
                    np.add.at(Fd, [f.ix[q] for q in ids], Re / d * np.einsum('pfc,pc,p->f', V, uo, w))
            du, _, ff = f.lin(np.zeros(f.nl), Fd, g); P.append(ff.reshape(-1, 3)[0].tolist()); do = (f, du)
        old = (f, f.u)
    return F, P, info
