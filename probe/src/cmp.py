"""the whole step, plain and quick, same points: python cmp.py OUT.json h degrees density_per_step room(lo;hi) [both|quick] [solve] [more]"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time
import numpy as np
import lean, quick
from lean import Box, Room, lengths, rot
out, h, deg, al = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
hi = eval(sys.argv[5]); which = sys.argv[6]; solve = int(sys.argv[7]); more = eval(sys.argv[8], {}) if len(sys.argv) > 8 else {}
cen, half = more.pop("c", (2.4, 3.07, 2.9)), more.pop("half", (1., .8, .6))
arg = dict(tensor=2, gs=2, inward=True, reach=3., n=4, layers=lengths(1.0, al, h, least=1 / 16)); arg.update(more)
b0 = Box(cen, half, rot((0, 0, 1), np.radians(deg))); b1 = Box(np.array(cen) + (.05 * h, 0, 0), half, b0.R)
rows = {}
Plain = lean.Space
res = {}
if which != "plain": 
    Mq = quick.use(); m = Mq(Room((0, 0, 0), hi), b0, h, **arg); m.step(Box(cen, half), None, V=np.eye(6)[0]) if 0 else None
for kind in ["plain", "quick"] if which == "both" else [which]:
    lean.Space = Plain if kind == "plain" else quick.Space
    m = (lean.March if kind == "plain" else quick.March)(Room((0, 0, 0), hi), b0, h, **arg)
    n = m.space.n
    if kind == "quick":     # compile first
        from numba import config
        X = np.array([[.1, .1, .1], [.1, .1, .2]]); 
    g = np.random.default_rng(1)
    if solve:
        q0 = m.step(b0, None, V=np.array([1., .3, .1, .2, .1, .3])); m.rho = al; 
        for k in quick.CLK: quick.CLK[k] = 0.
        q = m.step(b1, 1.0 if al else None, V=np.array([1., .3, .1, .2, .1, .3]))
        rows[kind] = dict(S0=q0["S"], S=q["S"], fluid=q["fluid"], loss=q["loss"], K=q["K"], Kold=q["Kold"], Kdiff=q["Kdiff"], points=q["points"], unknowns=q["unknowns"], nnz=q["nnz"], setup0=q0["t_setup"], setup=q["t_setup"], solve=q["t_solve"],
                          clock=dict(quick.CLK) if kind == "quick" else {}, vol=q["volume"] + q["volume_body"] - float(np.prod(hi)))
        print(kind, {k: v for k, v in rows[kind].items() if k[0] != "S"}, np.diag(q["S"]), flush=True)
    else:
        new = lean.Space(m.room, b1, **m.arg)
        for rep in range(2 if kind == "quick" else 1):
            for k in quick.CLK: quick.CLK[k] = 0.
            m.cache = {}
            t = time.time(); r = m.assemble(new); t = time.time() - t
        perm = np.concatenate([np.arange(m.space.start[f], m.space.start[f] + (new.m if f == "p" else 3 * (int(np.prod(new.gb)) if new.carried(f) else new.m))) for f in new.fields] + [n - 6 + np.arange(6)])
        res[kind] = [(lambda A: (A + A.T)[perm][:, perm])(r[i].tocsr()) for i in (0, 1)]
        rows[kind] = dict(time=t, points=m.info["points"], nnz=int(r[0].nnz), clock=dict(quick.CLK) if kind == "quick" else {})
        print(kind, rows[kind], flush=True)
    json.dump(rows, open(out, "w"), default=float)
if len(res) == 2:
    for i in (0, 1):
        A, B = res["plain"][i], res["quick"][i]
        d = np.sqrt(np.maximum(A.diagonal(), 0)); u = d > 1e-13 * d.max()
        s = np.where(u, 1 / np.where(u, d, 1), 0)
        import scipy.sparse as sp
        D = abs(sp.diags(s) @ (A - B) @ sp.diags(s))
        rows["diff%d" % i] = float(D.max()); print("largest difference, scaled by the diagonal", D.max(), "used", u.sum(), "plain", abs(A - B).max() / abs(A).max())
    json.dump(rows, open(out, "w"), default=float)
