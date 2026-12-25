"""Kick of rows that are born at once, as algebra (no time stepping).
A 6 x 6 box of bilinear vector functions with one row a cell (as toy2d).  In one cell a strip
[x0, x0 + eps] x [y0, y0 + h] is cut off as a new piece and gets rows of its own:
row 0 = integral of the divergence over the strip, row 1 = the same times the coordinate along it.
The old field (steady flow of the coarse space) does not meet them.
  kick   = distance of the old field from the new admissible set, mass norm      = sqrt(m' S^-1 m)
  read   = what the lid's force reads of it (impulse)                              = (B Mi M L)' S^-1 m
  static = the same two with the viscous form instead of the mass (a force step, no dt in it)
Carriers offered to the new rows:
  none  : lattice functions only
  cell  : + a cell-sized bubble pair (control: size does not go with the piece)
  even  : + one function across the strip's inner face, width eps (normal component, even along the face)
  both  : + the same times an odd factor along the face
"""
import sys, json, math
import numpy as np
from scipy.linalg import null_space

def gl(n):
    x, w = np.polynomial.legendre.leggauss(n); return (x + 1) / 2, w / 2

def build(eps, carriers, N=6, cell=(2, 4), rows=(0, 1)):
    h = 1.0 / N; nn = (N + 1) ** 2; nid = lambda i, j: i + (N + 1) * j
    nex = {'none': 0, 'cell': 2, 'even': 1, 'both': 2}[carriers]
    ndof = 2 * nn + nex
    M = np.zeros((ndof, ndof)); A = np.zeros((ndof, ndof)); Bc = np.zeros((N * N, ndof)); Bn = np.zeros((2, ndof))
    gx, gw = gl(4)
    for ci in range(N):
        for cj in range(N):
            cuts = [0.0, 1.0]
            if (ci, cj) == cell: cuts = sorted(set([0.0, eps / h, min(2 * eps / h, 1.0), 0.5, 1.0]))
            for a in range(len(cuts) - 1):
              for b0, b1 in ((0.0, 0.5), (0.5, 1.0)):
                for qx, wx in zip(gx, gw):
                    for qy, wy in zip(gx, gw):
                        s = cuts[a] + (cuts[a + 1] - cuts[a]) * qx; t = b0 + (b1 - b0) * qy
                        w = wx * wy * (cuts[a + 1] - cuts[a]) * (b1 - b0) * h * h
                        F = []    # (dof, component, value, d/dx, d/dy)
                        for (p, q, f, fx, fy) in ((0, 0, (1-s)*(1-t), -(1-t), -(1-s)), (1, 0, s*(1-t), (1-t), -s),
                                                  (0, 1, (1-s)*t, -t, (1-s)), (1, 1, s*t, t, s)):
                            for c in range(2): F.append((2 * nid(ci + p, cj + q) + c, c, f, fx / h, fy / h))
                        if (ci, cj) == cell and nex:
                            if carriers == 'cell':
                                hs = 1 - abs(2 * s - 1); hsd = -2 * np.sign(2 * s - 1); ht = 1 - abs(2 * t - 1); htd = -2 * np.sign(2 * t - 1)
                                for c in range(2): F.append((2 * nn + c, c, hs * ht, hsd * ht / h, hs * htd / h))
                            else:
                                z = s * h / eps                  # hat across the inner face s = eps / h, width eps each side
                                hz = max(0.0, 1 - abs(z - 1)); hzd = (-np.sign(z - 1) / eps) if 0 < z < 2 else 0.0
                                e = 4 * t * (1 - t); ed = 4 * (1 - 2 * t) / h
                                F.append((2 * nn, 0, hz * e, hzd * e, hz * ed))
                                if carriers == 'both':
                                    o = e * (2 * t - 1); od = (ed * (2 * t - 1) + e * 2 / h)
                                    F.append((2 * nn + 1, 0, hz * o, hzd * o, hz * od))
                        instrip = (ci, cj) == cell and s * h < eps
                        for (i, c, f, fx, fy) in F:
                            dv = fx if c == 0 else fy
                            Bc[ci + N * cj, i] += w * dv
                            if instrip:
                                Bn[0, i] += w * dv; Bn[1, i] += w * dv * (2 * t - 1)
                            for (j, c2, f2, fx2, fy2) in F:
                                if c2 == c:
                                    M[i, j] += w * f * f2; A[i, j] += w * (fx * fx2 + fy * fy2)
    fixed = np.zeros(ndof, bool); L = np.zeros(ndof)
    for i in range(N + 1):
        for j in range(N + 1):
            if i in (0, N) or j in (0, N): fixed[2 * nid(i, j)] = fixed[2 * nid(i, j) + 1] = True
            if j == N: L[2 * nid(i, j)] = math.sin(math.pi * i / N) ** 2
    return dict(M=M, A=A, Bc=Bc, Bn=Bn[list(rows)], fr=np.where(~fixed)[0], L=L, nn=nn, ndof=ndof, h=h)

def kick(eps, carriers, rows=(0, 1)):
    d = build(eps, carriers, rows=rows); M, A, Bc, Bn, fr, L, nn = d['M'], d['A'], d['Bc'], d['Bn'], d['fr'], d['L'], d['nn']
    nb = np.array([k for k in fr if k < 2 * nn])
    Zc = np.zeros((d['ndof'], 0)); Z = null_space(Bc[:, nb], rcond=1e-11); Zc = np.zeros((d['ndof'], Z.shape[1])); Zc[nb] = Z
    Z = null_space(Bc[:, fr], rcond=1e-11); Zn = np.zeros((d['ndof'], Z.shape[1])); Zn[fr] = Z
    Lh = L.copy(); Lh[nb] += np.linalg.lstsq(Bc[:, nb], -Bc @ L, rcond=None)[0]
    xo = Zc @ np.linalg.solve(Zc.T @ A @ Zc, -Zc.T @ A @ Lh) + Lh         # old field: steady coarse flow, lid speed 1
    m = Bn @ xo
    out = dict(eps=eps, carriers=carriers, rows=list(rows), misfit=[float(v) for v in m])
    for name, W in (('mass', M), ('visc', A)):
        Wi = Zn @ np.linalg.solve(Zn.T @ W @ Zn, Zn.T)
        S = Bn @ Wi @ Bn.T; lam = np.linalg.solve(S, m)
        dx = -Wi @ Bn.T @ lam                                             # the change the new rows force
        assert abs(Bn @ (xo + dx)).max() < 1e-9 * (abs(m).max() + 1e-300)
        out[name + '_kick'] = float(math.sqrt(m @ lam))                   # its size in that norm
        out[name + '_read'] = float(Lh @ W @ dx)                          # what the lid reads: impulse (mass) or force step (visc)
    out['mass_old'] = float(math.sqrt(xo @ M @ xo)); out['force_old'] = float(Lh @ A @ xo)
    return out

if __name__ == '__main__':
    import os; os.makedirs('out', exist_ok=True); res = []
    h = 1 / 6
    for carriers in ('none', 'cell', 'even', 'both'):
        for rows in ((0,), (0, 1)):
            for f in (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 1e-3, 1e-4):
                o = kick(f * h, carriers, rows); o['frac'] = f; res.append(o); print(json.dumps(o), flush=True)
    json.dump(res, open('out/rowkick.json', 'w'))
