"""python march.py OUT.npz SCENE key=value ...: a body carried along x in a box room; one matrix a step, several stops side by side."""
import sys, json, time, resource
import numpy as np
import tie, slv
from scenes import scene, pose, rate
a = dict(h="1", fields="chi+lay", n="4", nst="32", stops="d,1e-4,1e-6,1e-8", threads="4", tie="1", carry="0", big="16000", iters="1", tight="0", sub=".5", edge="1", eps="1e-7", smo="1")
for t in sys.argv[3:]: k, v = t.split("="); assert k in a, k; a[k] = v
s = scene(sys.argv[2]); h = float(a["h"]); al = s["rho"] / s["dt"]; L0 = min(al ** -.5, h / 16); Ls = [L0 * 4 ** k for k in range(9) if L0 * 4 ** k <= .5 * h * (1 + 1e-9)]; half = np.array(s["body"]["half"]); room = np.r_[s["room"]["lo"], s["room"]["hi"]]
stops = [None if v == "d" else float(v) for v in a["stops"].split(",")]; nv = len(stops); st = min(int(a["nst"]), s["steps"]); CB = np.array([.5, .5, .5]); old = None; out = dict(F=[], T=[], it=[], own=[], res=[], sec=[], E=[], nnz=[], jumpb=[]); t0 = time.time()
for m in range(st + 1):
    t1 = time.time(); c, R = pose(s, m * s["dt"]); V = np.r_[rate(s, m * s["dt"])]; assert np.allclose(R, np.eye(3)); sh = -(c - pose(s, 0)[0]) if a["carry"] == "1" else np.zeros(3); cb = -(c - pose(s, 0)[0]) + h * CB if a["carry"] == "2" else None
    S = tie.Space(room, [[np.r_[c - half, c + half]]], h, shift=sh, fields=a["fields"].split("+"), n=int(a["n"]), tie=a["tie"] == "1", eps=float(a["eps"]), sub=float(a["sub"]), edge=a["edge"] == "1", smo=a["smo"] == "1", lam=min(Ls), rho=al if m else 0., grade=[4 * L for L in Ls if 4 * L < h], threads=int(a["threads"]), Ls=Ls, most=1000, carry=cb, old=old if m else None, V=(Vo, xo) if m else None); t2 = time.time()
    B = np.column_stack([S.b, S.g - (S.b @ V)[:, None]]); sv = slv.Solver(S, wide=3, stride=2) if any(stops) or a["tight"] == "1" else None
    if a["tight"] == "1":
        X = np.zeros(B.shape); k0 = (V @ S.E0 @ V); res = 0.
        for j in range(B.shape[1]): X[:, j], r = slv.solve(sv, B[:, j], X[:, j], S.b, np.ones(6), k0, stop=-1, most=30, tight=1e-15); res = max(res, r["last"][2])
    else: X, res = slv.direct(S, B, int(a["big"]))
    E = S.E0 - S.b.T @ X[:, :6]; E = (E + E.T) / 2; X = X[:, 6:]; t3 = time.time(); it = np.full(nv, 0); own = np.zeros(nv); y = np.zeros((S.nd, nv)); g0 = np.zeros((6, nv)) if m == 0 else S.f0; ap = 0.
    en = float(V @ E @ V); H = []
    for j in range(nv):
        xs = X[:, 0 if m == 0 else j]; b = B[:, 6 + (0 if m == 0 else j)]
        if stops[j] is None: y[:, j] = xs; continue
        x0 = None if m == 0 else xw[S.act, j]
        y[:, j], r = slv.solve(sv, b, xs, S.b, np.sqrt(en * np.diag(E)), en, stop=stops[j], most=120, x0=x0); it[j] = len(r["hist"]) - 1 if r["last"][0] < stops[j] and len(r["hist"]) < 30 else -9; own[j] = float(np.abs(S.b.T @ (y[:, j] - xs))[0])
    f = (S.b.T @ y) + (S.E0 @ V)[:, None] - g0; out["F"].append(f[:3]); out["T"].append(f[3:]); out["it"].append(it); out["own"].append(own); out["res"].append(res); out["E"].append(E); out["nnz"].append(S.K.nnz); out["sec"].append([t2 - t1, t3 - t2, time.time() - t3])
    S.g = np.zeros((S.nd, 0)); old = S; Vo, xo = V, y; xw = np.zeros((S.ND, nv)); xw[S.act] = y; S.K = S.b = None
    print(m, S.nd, S.npts, np.round(f[0], 3), it, "res %.0e" % res, np.round(out["sec"][-1]), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 1), flush=True)
    np.savez(sys.argv[1], **{k: np.array(v) for k, v in out.items()}, stops=np.array([0 if v is None else v for v in stops]), mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, nd=S.nd)
