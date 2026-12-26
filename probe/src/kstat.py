"""python kstat.py SEED SCENE LEVEL K0 K1 VARIANT,.. [H] [every]: kinetic energy the space itself makes at the poses of steps K0..K1, no history.
A: least of density/(2 T) |v|^2 + viscous work for T = one step; B: the same for T = time since the start; C: one single step from the start field to this pose; I: T infinite."""
import sys, os, json, gzip, time, numpy as np, presentx as px, prx, stepx
from iface import pose, rate, nbody
from var import setv, scene
import gen
from run import plain
seed, n, lev, a, b = int(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:6]); H = float(sys.argv[7]) if len(sys.argv) > 7 else 1.; ev = int(sys.argv[8]) if len(sys.argv) > 8 else 1
sc, bare = scene(seed, n); dt, N = gen.steps(sc)[lev]; os.makedirs('out', exist_ok=True); b = min(b, N)
class Zero:
    """a field at rest"""
    def at(s, X, us): return [np.zeros((len(X), 2))]
    def divat(s, X, u): return np.zeros(len(X))
    def gradat(s, X, z): return np.zeros((len(X), 2))
for vn in sys.argv[6].split(','):
    win = [k*dt for k in np.linspace(a, b, min(b-a+1, 9))]; setv(vn, bare, win); o = []; t0 = time.time(); off = np.array(sc['off'])*H; co = vn == 'co'
    S0 = px.space(bare, pose(bare, 0.), H, tuple(off), sc['rho'], dt=dt); q0 = rate(bare, 0.).ravel(); u0, z0 = stepx.start(S0, q0); zz = z0 is not None
    for k in range(a, b+1, ev):
        t = k*dt; P = pose(bare, t); q = rate(bare, t).ravel(); r = dict(k=k)
        S = px.space(bare, P, H, tuple(off+P[0, :2] if co else off), sc['rho'], old=None if co else S0, dt=dt)
        for nm, T, (So, uo, zo, qo) in (('A', dt, (Zero(), None, 0. if zz else None, 0*q)), ('B', max(t, dt), (Zero(), None, 0. if zz else None, 0*q)), ('C', max(t, dt), (S0, u0, z0, q0))):
            Bk, Ck = S.B, S.C; e = stepx.step(S, So, uo, zo, q, qo, T)[3]; r[nm] = e['K']; r[nm+'D'] = e['D']; r[nm+'r'] = e['Kr']; S.B, S.C = Bk, Ck
        S.resist(); v = S.u[:, :S.nm]@q; r['I'] = .5*float(v@(S.M@v)); o.append(r)
    f = 'out/kstat_%d_%s_l%d_%s_h%g_%d.json.gz' % (seed, n, lev, vn, H, a); gzip.open(f, 'wt').write(json.dumps(plain(dict(seed=seed, scene=n, lev=lev, var=vn, h=H, dt=dt, rho=sc['rho'], rows=o)))); print(f, round(time.time()-t0), flush=True)
