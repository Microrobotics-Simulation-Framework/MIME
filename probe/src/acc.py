# acc.py: the answer itself with and without the extra face function: dissipation J = F.u of the flow driven by a smooth body force, against finer lattices.
import numpy as np, json, sys, argparse, time
import dvx as dv, stripx


def load(sv, geo):
    lv = sv.lv[0]; mesh = lv['mesh']; F = np.zeros(lv['K'].shape[0]); n0 = 2 * mesh.npt; xof = {}
    for k, (c0, c1, ax) in enumerate(lv['xf']):
        xof.setdefault(c0, []).append((n0 + k, ax, 1)); xof.setdefault(c1, []).append((n0 + k, ax, 0))
    for ci, c in enumerate(mesh.cells):
        cols, Cd = mesh.cellmap(ci); X, Y, W = dv.volquad(c, geo); ps, _, _ = dv.psi(c, geo, X, Y)
        fx = np.cos(1.1 * Y + 0.3) + 0.2 * X; fy = np.sin(1.7 * X)
        F[2 * cols] += Cd.T @ (ps.T @ (W * fx)); F[2 * cols + 1] += Cd.T @ (ps.T @ (W * fy))
        for (j, ax, side) in xof.get(ci, []):
            F[j] += (W * (fx if ax == 0 else fy)) @ dv.psix(c, geo, X, Y, ax, side)[0]
    return F


def solve(sv, F, maxit=200):
    K = sv.lv[0]['K']; u = np.zeros(len(F)); r = F.copy(); z = sv.cycle(r); p = z.copy(); rz = r @ z; r0 = rz; J = []
    for k in range(maxit):
        q = K @ p; a = rz / (p @ q); u += a * p; r -= a * q; J.append(F @ u); z = sv.cycle(r); rn = r @ z
        if rn < 1e-20 * r0 or (k > 5 and abs(J[-1] - J[-3]) < 1e-12 * abs(J[-1])):
            break
        p = z + rn / rz * p; rz = rn
    return float(F @ u), k + 1, float(np.linalg.norm(sv.lv[0]['G'] @ u))


ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, nargs=2, default=[0, 1]); ap.add_argument('--origins'); ap.add_argument('--o', type=float, nargs=2)
ap.add_argument('--M', type=int, nargs='+', default=[1, 2, 4, 8]); ap.add_argument('--L', type=int, default=2); ap.add_argument('--gap', type=float, default=0.2); ap.add_argument('--out')
a = ap.parse_args(); O = json.load(open(a.origins))[a.part[0]::a.part[1]] if a.origins else [a.o]
for (ox, oy) in O:
    for m in a.M:
        dv.H0 = 1.0 / m; dv.NX = dv.NY = 4 * m
        for form in ('none', 'face', 'even'):
            dv.XF = form != 'none'; dv.XEVEN = form == 'even'; geo = stripx.geo_of('thick', a.L, ox, oy, a.gap); geo.wlen = dv.H0
            t = time.time(); sv = dv.setup(a.L, geo); F = load(sv, geo); J, k, row = solve(sv, F)
            r = dict(ox=ox, oy=oy, m=m, form=form, J=J, steps=k, row=row, n=sv.lv[0]['K'].shape[0], secs=time.time() - t); print(json.dumps(r), flush=True)
            if a.out: open(a.out, 'a').write(json.dumps(r) + '\n')
