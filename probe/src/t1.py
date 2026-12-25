"""checks of the assembly: gradients of the face functions, continuity across leaf-faces, rows against volume integrals,
reciprocity and dissipation, form by form"""
import sys, numpy as np
from bf import *
tri = (np.array([0.1, 2.3, 4.4]), np.array([0.6, 0.6, 0.6]))
sq = (0.3 + np.pi / 2 * np.arange(4), np.full(4, 1.3))
me = Mesh(14, 14, [(4, 4, 8, 8), (10, 10, 13, 14)])
Q = Quad(8); rg = np.random.default_rng(1)
for name, bd, c in (('sq', sq, (7.13, 7.07)), ('tri', tri, (7.62, 7.03)), ('tip', tri, (6.2, 6.71))):
    for form in ('none', 'BW', 'bn'):
        p = Pose(me, [polybody(c, *bd)], 1.0, form); S = Sys(p, Q, {})
        gerr = jump = 0
        for n in range(me.nl):
            h = me.hc[n]
            if p.bub[n]:
                x, y = rg.random(40) * h, rg.random(40) * h; e = 1e-7
                V, GX, GY = p.local(n, x, y)
                gx = (p.local(n, x + e, y)[0] - p.local(n, x - e, y)[0]) / (2 * e); gy = (p.local(n, x, y + e)[0] - p.local(n, x, y - e)[0]) / (2 * e)
                sc = np.abs(GX).max() + np.abs(GY).max()
                q = np.quantile(np.abs(gx - GX).max(1) + np.abs(gy - GY).max(1), 0.85); gerr = max(gerr, q / sc)
        z = rg.standard_normal(p.ns); z[:me.nn][me.boxn] = 0
        for f, (o, pos, st, L, cm, cp, hang) in enumerate(me.faces):
            if p.fd[f] is None: continue
            vals = []
            al = np.concatenate([a + (b - a) * rg.random(9) for a, b in p.fd[f]['bits']])
            for n in (cm, cp):
                ax = 0 if o == 'v' else 1
                xf = (pos - me.i0[n, ax]) * me.q; off = (st - me.i0[n, 1 - ax]) * me.q
                X, Y = (np.full_like(al, xf), al + off) if o == 'v' else (al + off, np.full_like(al, xf))
                T, ids = p.gather(n)
                # normal component: face functions of this orientation only
                zz = z.copy()
                for k, cc in enumerate(p.bubcomp):
                    if cc != ax: zz[p.b0 + k] = 0
                vals.append(p.local(n, X, Y)[0] @ (T @ zz[ids]))
            jump = max(jump, np.abs(vals[0] - vals[1]).max())
        # rows against volume integrals of q div(w v)
        rerr = 0
        zv = np.where(S.ok, rg.standard_normal(S.nd), 0).reshape(-1, 2); r = S.B @ zv.ravel()
        for n in p.geo:
            Z = split(p.geo[n], p.blines(n)); x, y, wq, ix = Q.pts(Z); w, wx, wy = weight(Z, ix, x, y)
            V, GX, GY = p.local(n, x, y); T, ids = p.gather(n); u = T @ zv[ids]
            div = (V * wx[:, None] + GX * w[:, None]) @ u[:, 0] + (V * wy[:, None] + GY * w[:, None]) @ u[:, 1]
            xm, ym = wq @ x / wq.sum(), wq @ y / wq.sum(); l = p.own[n]['l']
            for k, q in enumerate((np.ones_like(x), (x - xm) / l[0], (y - ym) / l[1])):
                rerr = max(rerr, abs(wq @ (q * div) - r[3 * n + k]) / (wq @ np.abs(q * div) + 1e-300))
        F1, v1, l1 = S.drag((1, 0)); F2, v2, l2 = S.drag((0, 1))
        U = np.array([1., 0]); D = v1 @ (S.K @ v1) + 2 * v1 @ S.kpsi[0] + S.kpp[0, 0]
        d = S.K.diagonal()[S.ok]; d = d[d > 0]
        print('%-4s %-6s nk %d nb %d  grad %.0e  jump %.1e  rows-vol %.1e  recip %.1e  diss %.1e  F1 %.8f %.8f' % (name, form, S.nk, p.nb, gerr, jump, rerr, abs(F1[1] - F2[0]) / abs(F1[0]), abs(D + F1[0]) / D, *F1))
