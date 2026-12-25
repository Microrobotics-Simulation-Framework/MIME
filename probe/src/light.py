import numpy as np, fd, poses
from core import gauss

class Light:

    def __init__(s, a, b, ecc, off, d, h0, regions, lk, r, box=16, ng=4, ends=None):
        s.r = r
        s.hook = None
        n0 = round(box / h0)
        org = -np.ones(3) * box / 2
        d = np.asarray(d, float)
        C = np.array([off + ecc * d, off]) if ends is None else np.array(ends, float)
        R = np.array([a, b], float)
        L = len(regions)
        s.L = L
        lk = np.asarray(lk, float)
        s.o = [np.zeros(3, np.int64)]
        s.n = [n0]
        for k, (c, hw) in enumerate(regions, 1):
            hp = h0 / 2 ** (k - 1)
            lo = np.floor((np.array(c) - hw - org) / hp).astype(int)
            hi = np.ceil((np.array(c) + hw - org) / hp).astype(int)
            m = int((hi - lo).max())
            m = min(m, s.n[-1])
            lo = np.clip(lo, s.o[-1], s.o[-1] + s.n[-1] - m)
            s.o.append(2 * lo)
            s.n.append(2 * m)
        sh = [(2 * n + 3,) * 3 for n in s.n]
        s.sh = sh
        s.sz = np.cumsum([0] + [3 * int(np.prod(x)) for x in sh])
        s.org, s.h0, s.C, s.R, s.lk, s.box = (org, h0, C, R, lk, box)
        gx, gw = gauss(ng)
        fx, fw = gauss(4)
        s.leaf = []
        s.nleaf = []
        ge, ce, pv = ([], [], [])
        s.e0 = 0.0
        for K in range(L + 1):
            h = h0 / 2 ** K
            I = np.argwhere(np.ones((s.n[K],) * 3, bool)) + s.o[K]
            lo = org + h * I
            far = np.maximum(abs(lo - C[0]), abs(lo + h - C[0]))
            near = np.maximum(0, np.maximum(lo - C[1], C[1] - lo - h))
            I = I[(np.linalg.norm(far, axis=1) > a) & (np.linalg.norm(near, axis=1) < b)]
            if K < L:
                p = I * 2
                I = I[~((p >= s.o[K + 1]) & (p < s.o[K + 1] + s.n[K + 1])).all(1)]
            cnt = 0
            for J in np.array_split(I, max(1, len(I) // 300)):
                nc = len(J)
                if nc == 0:
                    continue
                o = [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
                fd.asm(J.astype(np.int64), 0, h, org, C, R, d.copy(), lk[:1], gx, gw, fx, fw, np.ones((nc, 1, 27)), 0, *o)
                v = o[6] > 0
                cnt += int(v.sum())
                s.leaf += [(K, tuple(x)) for x in J[v]]
                ge.append(o[3][v].ravel())
                ce.append(o[4][v].ravel())
                pv.append(o[7][v])
                s.e0 += o[5][v].sum()
            s.nleaf.append(cnt)
        s.piv = np.concatenate(pv)
        s.nrow = 4 * len(s.leaf)
        s.one = np.concatenate(ce)
        s.one /= np.linalg.norm(s.one)
        s.ge = s.proj(np.concatenate(ge))
        s.e0 = float(s.e0)

    def proj(s, p):
        return p - s.one * (s.one @ p)

def build(pose, L, m, r, h, ecc):
    O, Dd = poses.poses()
    off, d = (O[pose], Dd[pose])
    mid = O[pose] + (ecc + 3 + (4 - ecc) / 2) * d
    return (Light(3, 7, ecc, off, d, h, [(mid, m * h / 2 ** k) for k in range(1, L + 1)], [h] * (L + 1), r), None, d)
