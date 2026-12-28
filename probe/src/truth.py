"""Fitted truth, stand-alone. No spline code is used.
    from truth import truth
    r = truth([outline1, outline2], [mu1, mu2], room=(8., 6.))      outlines: (n, 2) corners in the room, not touching; mu: stiffness (viscosity x time step of the solid) against fluid 1; 1e6 = rigid
    r.P      power matrix: speed-power of load j under load i. Loads per body: force x, force y (size 1, spread evenly), and the turning force field (-y, x)/area about its centre (its torque is polar moment/area)
    r.own    change in % of each P[i, i] against a coarser mesh: the truth's own error
    r.at(x)  speeds (points, 2, loads)
Options: rho (density/step of the fluid), rhob (extra inside each body), fine (.3; smaller = finer), loads (list of (body, function x -> force per area))."""
import numpy as np
from types import SimpleNamespace as NS
from core import FEM, mesh, pct
from film import fsize
def rigid_loads(P, i):
    P = np.asarray(P, float); Q = np.roll(P, -1, 0); k = P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]; A = k.sum()/2; c = ((P+Q)*k[:, None]).sum(0)/(6*A); A = abs(A); o = lambda x: np.ones(len(x))/A
    return [(i, lambda x: np.stack([o(x), 0*o(x)], 1)), (i, lambda x: np.stack([0*o(x), o(x)], 1)), (i, lambda x: np.stack([-(x[:, 1]-c[1]), x[:, 0]-c[0]], 1)/A)]
def truth(polys, mus, room=(8., 6.), rho=0., rhob=None, fine=.3, loads=None, mu=1., layer=None):
    polys = [np.asarray(p, float) for p in polys]; sc = NS(b=[NS(mu=m, rho=r) for m, r in zip(mus, rhob or [0.]*len(mus))], room=room, mu=mu, rho=rho); L = loads or [l for i, p in enumerate(polys) for l in rigid_loads(p, i)]; ly = layer or (.5*rho**-.5 if rho else 1.); cr = []
    for p in polys: a, b = p-np.roll(p, 1, 0), np.roll(p, -1, 0)-p; t = np.abs(np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))); cr += [p[t > .3]] if (t > .3).any() else []   # real corners get small triangles
    r = [FEM(sc, mesh(polys, room, fsize(polys, room, a, min(lo, ly*lo/.05), .5, fl, cr)), L) for a, lo, fl in ((fine*1.6, .07, .004), (fine, .045, .0012))]; r[1].own = pct(r[0].P, r[1].P)[0]; r[1].at = lambda x: at(r[1], x); return r[1]
def at(f, x):                                      # speeds at points
    from scipy.spatial import cKDTree
    V, T = f.V, f.T; k = cKDTree(V[T].mean(1)); _, c = k.query(x, 40); o = np.zeros((len(x), 2, f.z.shape[1])); left = np.ones(len(x), bool)
    for j in range(40):
        q = np.flatnonzero(left)
        if not len(q): break
        t = c[q, j]; a = V[T[t, 0]]; M = np.stack([V[T[t, 1]]-a, V[T[t, 2]]-a], 2); r = np.linalg.solve(M, (x[q]-a)[..., None])[..., 0]; k_ = (r.min(1) > -1e-9) & (r.sum(1) < 1+1e-9); q, t, r = q[k_], t[k_], r[k_]; B = FEM.p2(r)[0]
        for d in (0, 1): o[q, d] = np.einsum('qi,qil->ql', B, f.z[f.G[t]+d*f.N])
        left[q] = False
    o[left] = np.nan; return o
if __name__ == '__main__':                         # check against the free-space formula less the walls
    n = 720; t = np.arange(n)*2*np.pi/n; c = np.stack([np.cos(t), np.sin(t)], 1); a = .5
    r = truth([c*a+3.], [1e6], room=(6., 6.)); print('disc .5 in a 6 x 6 room: turning rate for torque 1:', r.P[2, 2]/(a*a/2)**2, ', own change %', r.own, '| exact in a ROUND room of radius 3:', (1/a**2-1/9)/(4*np.pi), ', without walls', 1/(4*np.pi*a*a), '(a square room lies between)')
