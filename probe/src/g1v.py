"""1-D: the mesh keeps its own nodal velocity (consistent mass M), the lattice field u is only the unknown of the step: min 1/2 (S u - v)' M (S u - v) + rem/2 sum w |u - I S u|^2 + energy; v = S u.  S: lattice functions at the mesh nodes, I: linear on an element."""
import sys, json
import numpy as np
from g1d import *


def runV(name, N, ratio, dt, T, rem=0.):
    X, rho, L, v0, ring, vac = case(name, N * ratio); l = np.diff(X); m = rho * l; ne = len(l); lat = Lat(N, ring); x = X.copy(); i = np.arange(ne)
    M = np.zeros((ne + 1, ne + 1)); np.add.at(M, (i, i), m / 3); np.add.at(M, (i + 1, i + 1), m / 3); np.add.at(M, (i, i + 1), m / 6); np.add.at(M, (i + 1, i), m / 6)
    free = np.ones(lat.n, bool)
    if not ring: free[[0, -1]] = False
    v = v0(X).astype(float); sub = max(1, int(np.ceil(4 / ratio))); e = np.repeat(i, 4 * sub); xi = np.tile(((np.arange(sub)[:, None] + G4) / sub).ravel(), ne); w = m[e] * np.tile(np.tile(W4 / sub, sub), ne)
    if not ring: v[[0, -1]] = 0
    E0 = E = .5 * v @ M @ v + 0.; up = -9; proj = 0.; mom = 0.; U0 = np.sqrt(2 * E0 * m.sum()); xs = x
    for k in range(int(round(T / dt))):
        S = lat.V(x); A = S.T @ M @ S; b = S.T @ (M @ v)
        if rem: V = lat.V(x[e] * (1 - xi) + x[e + 1] * xi); R = V - (1 - xi)[:, None] * S[e] - xi[:, None] * S[e + 1]; A = A + rem * R.T @ (w[:, None] * R)
        live = free & (S != 0).any(0) & (A.diagonal() > 0); z = fit(A, b, live); q = S @ z; proj += .5 * (q @ M @ q - v @ M @ v) / E0; mom = max(mom, abs((M @ (q - v)).sum()) / U0)
        u = newton(None, x, L, S, L, l, A, b, dt, live, False, z); v = S @ u; xs = x; x = x + dt * v
        if np.diff(x).min() <= 0: return dict(stop='fold', k=k)
        En = .5 * v @ M @ v + l @ L.all(np.diff(x) / l)[0]; up = max(up, (En - E) / E0); E = En
    y = (np.arange(4000) + .5) / 4000 * (X[-1] - X[0]) + X[0]; return dict(stop='end', E=E / E0, up=up, proj=proj, momp=mom, y=y, V=np.interp(y, X, v), xy=np.interp(y, X, x), r=rho[np.clip(np.searchsorted(X, y) - 1, 0, ne - 1)])


def errV(o, ref): q = np.interp(o['y'], ref['X'], ref['V']); return float(np.sqrt((o['r'] * (o['V'] - q) ** 2).sum() / (o['r'] * q ** 2).sum()))


if __name__ == '__main__':
    import t1d
    a = sys.argv[1:]; name = a[0]; T = t1d.T[name.split('-')[0]]
    for N in map(int, a[1].split(',')):
        for r in map(float, a[2].split(',')):
            for c in map(float, a[3].split(',')):
                dt = T / round(T * N / c); rs, rf = t1d.ref(name, dt), t1d.ref(name, 1 / 4096. if name[:3] != 'vac' else 1.2 / 4915); M = runM(name, N * r, dt, T); d = dict(case=name, N=N, ratio=r, cfl=c, EM=M['E'], Eref=rs['E'])
                g = (np.arange(4000) + .5) / 4000 * (M['X'][-1] - M['X'][0]) + M['X'][0]; mm = dict(y=g, V=np.interp(g, M['X'], M['V']), r=np.ones(4000)); d['evM'] = errV(mm, rs)
                for nm, f in (('V0', lambda: runV(name, N, r, dt, T)), ('V1', lambda: runV(name, N, r, dt, T, 1.)), ('P', None)):
                    if f: o = f(); d[nm] = dict(stop=o['stop']) if o['stop'] != 'end' else dict(ev=errV(o, rs), evt=errV(o, rf), E=o['E'], up=o['up'], proj=o['proj'], mom=o['momp'])
                    else: o = run(name, N, r, dt, T, 'P'); e = err(o, rs)[0] if o['stop'] == 'end' else None; d[nm] = dict(ev=e, evt=err(o, rf)[0], E=o['E'], up=o['up'], proj=o['proj']) if e else dict(stop=o['stop'])
                print(json.dumps(d), flush=True)
