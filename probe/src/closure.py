"""closure.py OUT CFG:POSE:L ...: does every piece close? Face area vectors from the face rule; wall area vectors from the ends of the volume rule's own
innermost lines (the end point, its two outer weights and the sphere's normal there); volume by the boundary against volume by the volume rule.
Scaled by the leaf's face h^2 and volume h^3. Then planted errors."""
import json, sys, time
import numpy as np
import geom
import geom_n                                                      # geom with the face rule's order free (two places); same numbers at 8
from geom import gauss01, near_far
from disc import Disc
from rigs import make, held
from geom import Rig
import disc as _disc

LINE = 1e-9                                                        # a tenth of the smallest planted error
ORD = [(4, 8), (8, 8), (16, 8), (4, 16), (16, 16)]


def rule(ng, nq):
    geom.G4, geom.W4 = gauss01(ng)
    geom_n.G8, geom_n.W8 = gauss01(nq)


def face_pts(r, k, I, x0, h, d, s, nq):
    y = x0.copy()
    y[d] += s * h
    nb = list(I)
    nb[d] += 2 * s - 1
    if r.in_region(k, tuple(nb)) and r.refined(k, tuple(nb)):
        sq = []
        for a in (0, 1):
            for b in (0, 1):
                z = y.copy()
                z[(d + 1) % 3] += a * h / 2
                z[(d + 2) % 3] += b * h / 2
                sq.append((z, h / 2))
    else:
        sq = [(y, h)]
    P, W = zip(*[geom_n.Rig.face_quad(r, z, t, d)[0] for z, t in sq])
    return np.concatenate(P), np.concatenate(W)


def wall(r, x0, h, P, W, ng):
    """wall points and vector weights read off the volume rule's lines"""
    P, W = P.reshape(-1, ng, 3), W.reshape(-1, ng)
    k = int(np.argmax(np.ptp(P, axis=1).max(0)))                   # the lines' direction
    g = geom.G4
    lo, hi = P[:, 0, k], P[:, -1, k]
    ln = (hi - lo) / (g[-1] - g[0])
    e = [lo - g[0] * ln, hi + (1 - g[-1]) * ln]
    wl = W.sum(1) / ln                                             # the two outer weights
    X, N = [], []
    for s in (0, 1):
        end = x0[k] + s * h
        on = np.abs(e[s] - end) > 1e-13 * 8
        q = P[on, 0].copy()
        q[:, k] = e[s][on]
        v0, v1 = q - r.C0, q - r.C1
        r0, r1 = np.linalg.norm(v0, axis=1), np.linalg.norm(v1, axis=1)
        body = np.abs(r0 - 3) < np.abs(r1 - 7)
        n = np.where(body[:, None], -v0 / 3, v1 / 7)               # out of the fluid
        # sign by geometry: at a line's high end the outward normal has a positive component along the line
        N.append(n / np.abs(n[:, k:k + 1]) * wl[on][:, None])
        X.append(q)
        if len(q) and not (n[:, k] * (2 * s - 1) > 0).all():
            raise RuntimeError('a wall end with the wrong side')
    return np.concatenate(X), np.concatenate(N)


def piece(r, k, I, x0, h, ng, nq, plant=None):
    q = r.vol_quad(x0, h)
    if q is None:
        return None
    P, W, cut = q
    c = x0 + 0.5 * h
    fac = []
    for d in range(3):
        for s in (0, 1):
            Pf, Wf = face_pts(r, k, I, x0, h, d, s, nq)
            fac.append((d, 2 * s - 1, Wf.sum(), (Wf * (Pf[:, d] - c[d])).sum()))
    Av = np.zeros(3)
    V3 = 0.0
    for d, sg, a, m in fac:
        Av[d] += sg * a
        V3 += sg * m
    wa = 0.0
    if cut:
        X, N = wall(r, x0, h, P, W, ng)
        Av += N.sum(0)
        V3 += (N * (X - c)).sum()
        wa = float(np.linalg.norm(N, axis=1).sum())
    v = W.sum()
    return dict(area=float(np.linalg.norm(Av)) / h**2, vol=float(V3 / 3 - v) / h**3, share=float(v) / h**3, wall=wa / h**2, wet=[f[2] / h**2 for f in fac],
                sgn=[(f[0], f[1]) for f in fac], Av=(Av / h**2).tolist(), cut=bool(cut and wa > 0))


def main(out, jobs):
    res = []
    for j in jobs:
        t0 = time.time()
        cfg, p, L = j.split(':')
        p, L = int(p), int(L)
        if cfg == 'e':
            off, d = held()
            r = Rig(off[p], d[p], 3.99, 1.0, L, 3.0)
        else:
            r = make(cfg, p, L)
        rule(4, 8)
        dc = Disc(r)
        lv = dc.leaves
        T = {}
        for ng, nq in ORD:
            rule(ng, nq)
            T[ng, nq] = [piece(r, l.k, l.I, l.x0, l.h, ng, nq) if (ng, nq) == (4, 8) or l.vol < l.h**3 * (1 - 1e-9) else None for l in lv]
        rule(4, 8)
        B = T[4, 8]
        cut = [i for i, b in enumerate(B) if b['cut']]
        rec = dict(job=j, pieces=len(lv), cut=len(cut), uncut_worst=[max([abs(b[q]) for b in B if not b['cut']] + [0.0]) for q in ('area', 'vol')])
        for o in ORD:
            a = np.array([[T[o][i]['area'], abs(T[o][i]['vol'])] if T[o][i] else [np.nan] * 2 for i in cut])
            rec['ng%d_nq%d' % o] = dict(area=np.nanquantile(a[:, 0], [.5, .9, 1]).tolist(), vol=np.nanquantile(a[:, 1], [.5, .9, 1]).tolist(),
                                        over_line=int(((a[:, 0] > LINE) | (a[:, 1] > LINE)).sum()), lost=int(np.isnan(a[:, 0]).sum()))
        # by level, with the rule as it is: worst area miss
        rec['by_level'] = [float(max([B[i]['area'] for i in cut if lv[i].k == k] + [0.0])) for k in range(L + 1)]
        # share of a piece's own surface: worst
        rec['worst_over_own_surface'] = float(max(B[i]['area'] / max(B[i]['wall'] + sum(B[i]['wet']), 1e-300) for i in cut))
        # planted: one wet face left out; and 1e-8 of a leaf's face taken from one wet face. told = new miss over the line and over 3 times the untouched one
        n = seen = told = n8 = seen8 = told8 = 0
        miss = []
        for i in range(len(lv)):
            b = B[i]
            A = np.array(b['Av'])
            for (d, s), w in zip(b['sgn'], b['wet']):
                if w <= 0:
                    continue
                e = np.zeros(3)
                e[d] = s
                x = float(np.linalg.norm(A - e * w))
                n += 1
                seen += x > LINE
                told += x > LINE and x > 3 * b['area']
                if not x > LINE or not x > 3 * b['area']:
                    miss.append(w)
                if w >= 1e-8:
                    x = float(np.linalg.norm(A - e * 1e-8))
                    n8 += 1
                    seen8 += x > LINE
                    told8 += x > LINE and x > 3 * b['area']
        rec['planted'] = dict(faces=n, over_line=seen, told_apart=told, largest_missed=max(miss + [0.0]), small=n8, small_over_line=seen8, small_told_apart=told8,
                              false_alarms=sum(b['area'] > LINE for b in B))
        w = max(cut, key=lambda i: B[i]['area'])
        rec['worst_piece'] = dict(level=lv[w].k, cell=list(map(int, lv[w].I)), **{q: B[w][q] for q in ('area', 'vol', 'share', 'wall', 'wet')}, raised={'%d_%d' % o: (T[o][w] or {}).get('area') for o in ORD})
        rec['seconds'] = time.time() - t0
        res.append(rec)
        print(j, rec['pieces'], rec['cut'], 'area %.1e %.1e %.1e' % tuple(rec['ng4_nq8']['area']), 'vol %.1e %.1e %.1e' % tuple(rec['ng4_nq8']['vol']),
              'raised %.1e %.1e' % (rec['ng16_nq16']['area'][2], rec['ng16_nq16']['vol'][2]), rec['planted'], round(rec['seconds']), flush=True)
        with open(out, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
