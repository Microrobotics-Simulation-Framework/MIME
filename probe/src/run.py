"""python run.py OUT key=value ...: one scene at one instant, one JSON."""
import sys, json, time, resource
import numpy as np
import tie, slv
a = dict(scene="S", h="1", fields="chi+lay", al="0", n="5", tie="1", turn="0", shift="", eps="1e-6", threads="4", stride="2", wide="3", ridge="1e-9", by="place", reach="2", smo="1", dr="1e-11", more="4", steps="1", direct="1", most="150", loads="0,1,2,3,4,5", least=".0625", gap=".1", Ls="", sub="1", big="14000", carry="", gr="", edge="0", lam="h")
for t in sys.argv[2:]: k, v = t.split("="); assert k in a, k; a[k] = v
h = float(a["h"]); al = float(a["al"])


def lengths(al, h, least): L = [min(al ** -.5, least * h) if al > 0 else least * h]; return L + [L[0] * 4 ** k for k in range(1, 9) if L[0] * 4 ** k <= .5 * h * (1 + 1e-9)]


box = lambda c, s: [c[0] - s[0], c[1] - s[1], c[2] - s[2], c[0] + s[0], c[1] + s[1], c[2] + s[2]]
g = float(a["gap"]); ball = a["scene"][0] == "O"
room, body = dict(S=([0, 0, 0, 8, 6, 6], box((2.4, 3.07, 2.9), (1, .8, .6))), P=([0, 0, 0, 8, 6, 6], box((2.4, 3.07, .6 + g), (1, .8, .6))), m=([0, 0, 0, 4, 4, 4], box((1.93, 2.07, 1.9), (.8, .6, .5))), p=([0, 0, 0, 4, 4, 4], box((1.93, 2.07, .3 + g), (.8, .6, .3))), t=([0, 0, 0, 3, 3, 3], box((1.46, 1.54, 1.42), (.6, .45, .4))), q=([0, 0, 0, 3, 3, 3], box((1.46, 1.54, .25 + g), (.6, .45, .25))),
                 O=([3, 3, 3, 3, 0, 0], [3.6, 3, 3.8, 1, 0, 0]), O0=([3, 3, 3, 3, 0, 0], [3, 3, 3, 1, 0, 0]), O2=([3, 3, 3, 3, 0, 0], [3 + 1.9 * .6, 3, 3 + 1.9 * .8, 1, 0, 0]))[a["scene"]]
t = np.radians(float(a["turn"])); Q = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1.]])
sh = np.array([float(v) for v in a["shift"].split("/")]) if a["shift"] else np.zeros(3)
Ls = [float(v) for v in a["Ls"].split("/")] if a["Ls"] else lengths(al, h, float(a["least"])); T = {}; t0 = time.time()
S = tie.Space(room, [[body]], h, Q, sh * h, fields=a["fields"].split("+"), n=int(a["n"]), tie=a["tie"] == "1", eps=float(a["eps"]), rho=al, grade=sorted({4 * L for L in Ls if 4 * L < h} | {float(v) * h for v in a["gr"].split("/") if v}), threads=int(a["threads"]), ball=ball, smo=a["smo"] == "1", edge=a["edge"] == "1", lam=min(Ls) if a["lam"] == "L" else None, reach=float(a["reach"]), Ls=Ls, most=1000, carry=(np.array([float(v) for v in a["carry"].split("/")]) - sh) * h if a["carry"] else None, sub=float(a["sub"]))
T["build"] = time.time() - t0; o = dict(a=a, Ls=Ls, unknowns=S.nd, film=S.nphi, nnz=int(S.K.nnz), row=S.K.nnz / S.nd, points=S.npts, clock=S.clock.tolist(), work=S.work.tolist(), cells=int(np.prod(np.ceil((np.array(S.vol) ** (1 / 3)) / h))), vol=float(S.vol)); print(o, T, flush=True); X = None
if a["steps"] == "1": t1 = time.time(); V = slv.Solver(S, wide=int(a["wide"]), stride=int(a["stride"]), ridge=float(a["ridge"]), by=a["by"]); T["setup"] = time.time() - t1; o.update(patches=V.npatch, big=V.big, bad=V.bad, nc=V.nc, patchnum=int(V.ip[-1]), filmnum=int(V.F.L.size)); print(T, flush=True)
ld = [int(m) for m in a["loads"].split(",")]
if a["direct"] == "1": t1 = time.time(); X, o["res"] = slv.direct(S, S.b, int(a["big"]), float(a["dr"]), int(a["more"])); T["direct"] = time.time() - t1
elif a["direct"] == "cg":
    d = np.diag(S.E0); X = np.zeros((S.nd, 6)); o["res"] = []
    for m in range(6): X[:, m], r = slv.solve(V, S.b[:, m], X[:, m], S.b, np.sqrt(d[m] * d), d[m], stop=-1, most=60); o["res"].append(r["last"][2])
if X is not None: E = S.E0 - S.b.T @ X; E = (E + E.T) / 2; o["E"] = E.tolist(); o["diag"] = np.diag(E).tolist(); print(np.round(np.diag(E), 4), o["res"], T, flush=True)
if a["steps"] == "1":
    o["spread"] = slv.spread(V); print("spread", o["spread"], flush=True); o["runs"] = {}; d = np.diag(E)
    for m in ld: t1 = time.time(); _, r = slv.solve(V, S.b[:, m], X[:, m], S.b, np.sqrt(d[m] * d), d[m], most=int(a["most"])); r["t"] = time.time() - t1; o["runs"][m] = r; print(m, r["energy"], r["force"], r["last"], round(r["t"], 1), flush=True)
o["T"] = T; o["mem"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576; json.dump(o, open(sys.argv[1], "w")); print("mem", o["mem"], "t", time.time() - t0)
