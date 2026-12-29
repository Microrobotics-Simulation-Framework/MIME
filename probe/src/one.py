"""python one.py SCENE OUT n,ntet;... c3;c4;...: one share of a step from a smooth old flow (the slow flow a moment before), by the frozen points and by the cloud's.
Prints resistances, push and energies against the last entry of the list (the truth), at rest and at the scene's density."""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, sys, time, resource, numpy as np, scipy.sparse as sp
import run, rule, quick, gather, cloud, travel, lean
from lean import Room, lengths, least
name, out, L = sys.argv[1], sys.argv[2], sys.argv[3].split(";"); start = float(sys.argv[4]) if len(sys.argv) > 4 else .2
s = run.scene(name); s["soft"] = True; r = s["room"]; room = Room(r["lo"], r["hi"]); b0, b1 = run.solid(s, start), run.solid(s, start + .01875); g = .375 * s["dt"]; rho = s["rho"]
M = cloud.fit(gather.fit(rule.March)); V = np.array([1., .3, -.2, .4, .3, -.5])
def make(q):
    a = dict(ntet=2, n=3)
    if q[0] == "c": a["n"] = 3
    else: a["n"], a["ntet"] = (int(v) for v in q.split(","))
    m = M(room, b0, 1., mu=1., rho=rho, fields="ap", reach=1.5, gs=2, tensor=2, inward=True, rise=4, ends=True, layers=lengths(1., rho / g, 1., least=least(b0, 1.)), workers=4, **a)
    m.two = q[0] == "c"
    if m.two: v = [int(z) for z in q[1:].split("r")]; m.nride, m.nroom = v[0], v[-1]
    return m
m = make("c4"); m.rho = 0.; m.step(b0, None, V=V); x0, S0, y0 = m.x, m.space, m.y; print("old flow made", m.info["points"], flush=True)
res = []
for q in L:
    m = make(q); t = time.time()
    for k in quick.CLK: quick.CLK[k] = 0.
    way = m.blend([(1., S0, x0, y0)], travel.Told(b0, b1, g)); mat = m.fluid(S0, x0)
    def src(X, way=way, mat=mat):
        Y = travel.back(X, way, g, 1, 2); v = mat.holds["speed"](Y); return v, np.stack([(~mat.where(Y)).astype(float), (v * v).sum(1)], 1)
    m.source = src; new = quick.Space(room, b1, **m.arg); K, A, rh, _, _, sq = m.assemble(new, S0, x0); ts = time.time() - t; z = dict(q=q, points=m.info["points"], set=round(ts, 1), vol=m.info["volume"], clk={k: round(v, 1) for k, v in quick.CLK.items() if v > .2})
    nf = new.nf
    for w, al in (("rest", 0.), ("dense", rho / g)):
        Q = sp.csr_matrix(K + al * A); KR = Q[:nf][:, nf:].toarray(); KK = Q[nf:][:, nf:].toarray(); KK = KK + np.triu(KK, 1).T; Y = m.solve(new, Q, np.concatenate([al * rh[:nf, None], -KR], 1)); z[w] = (KK + KR.T @ Y[:, 1:]).tolist(); z[w + "push"] = (al * rh[nf:] - KR.T @ Y[:, 0]).tolist()
    z["sq"] = sq; z["mem"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; res.append(z); print(q, z["points"], z["set"], "s", z["clk"], "vol %.2e mem %.1f" % (z["vol"], z["mem"]), flush=True); json.dump(res, open(out, "w"), default=float)
T = res[-1]
for z in res:
    o = [z["q"]]
    for w in ("rest", "dense"):
        a, b = np.array(z[w]), np.array(T[w]); d = np.sqrt(np.diag(b)); e = (a - b) / np.outer(d, d); p, q = np.array(z[w + "push"]), np.array(T[w + "push"]); F, G = a @ V - p, b @ V - q
        o.append("%s: resist. diag %s worst %.3f %%; force %.3f torque %.3f %%" % (w, np.round(100 * np.diag(e), 3), 100 * np.abs(e).max(), 100 * np.linalg.norm((F - G)[:3]) / np.linalg.norm(G[:3]), 100 * np.linalg.norm((F - G)[3:]) / np.linalg.norm(G[3:])))
    print(*o, "sq %.1e" % (z["sq"] / T["sq"] - 1), flush=True)
