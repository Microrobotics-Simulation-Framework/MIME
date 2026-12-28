"""python run.py OUT job=null|step|force key=value ...: one arm, one JSON."""
import sys, json, time, resource
import numpy as np
import anc, slv
a = dict(job="step", scene="cube", N="8", pose="off", tie="1", eps="1e-6", fields="chi", n="3", rho="0", grade="", stride="1", loads="0,2,4", threads="4", f4="0", shift="", coarse="1", sub="1", wide="3", tol="1e-8", most="300", Ls="8", lift="1", dens="1", gap=".1", th=".05")
for t in sys.argv[2:]: k, v = t.split("="); assert k in a, k; a[k] = v
Lr = float(a["Ls"]); N = int(a["N"]); h = Lr / N; c = Lr / 2
B = lambda x, y, z, X, Y, Z: [x, y, z, X, Y, Z]
sc = dict(cube=[[B(c - 1, c - 1, c - 1, c + 1, c + 1, c + 1)]], plate=[[B(c - 1, c - 1, float(a["gap"]), c + 1, c + 1, .5 + float(a["gap"]))]], none=[[B(c - .01, c - .01, c - .01, c + .01, c + .01, c + .01)]],
          two=[[B(c - 1.2, c - 1, c - 1, c - .05, c + 1, c + 1)], [B(c + .05, c - 1, c - 1, c + 1.2, c + 1, c + 1)]], sheet=[[B(c - 1.5, c - 1.5, 1., c + 1.5, c + 1.5, 1.05)]],
          ring=[[B(c - 1.5, c - 1.5, c - .4, c + 1.5, c - .6, c + .4), B(c - 1.5, c + .6, c - .4, c + 1.5, c + 1.5, c + .4), B(c - 1.5, c - .6, c - .4, c - .6, c + .6, c + .4), B(c + .6, c - .6, c - .4, c + 1.5, c + .6, c + .4)]],
          near=[[B(c - 1, c - 1, 1., c + 1, c + 1, 3.)]],
          slab=[[B(c - 1.5, c - 1.5, 1., c + 1.5, c + 1.5, 1. + float(a["th"]))]], block=[[B(c - 2.2, c - 2.2, c - 2.2, c + 2.2, c + 2.2, c + 2.2)]],
          hollow=[[B(c - 2.2, c - 2.2, c - 2.2, c + 2.2, c + 2.2, c - .35), B(c - 2.2, c - 2.2, c + .35, c + 2.2, c + 2.2, c + 2.2), B(c - 2.2, c - 2.2, c - .35, c - .35, c + 2.2, c + .35),
                   B(c + .35, c - 2.2, c - .35, c + 2.2, c + 2.2, c + .35), B(c - .35, c - 2.2, c - .35, c + .35, c - .35, c + .35), B(c - .35, c + .35, c - .35, c + .35, c + 2.2, c + .35)]])[a["scene"]]


def rot(ax, deg):
    v = np.array(ax, float); v /= np.linalg.norm(v); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); t = np.radians(deg); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


Q = dict(on=np.eye(3), off=np.eye(3), t26=rot((0, 1, 0), 26.565), t45=rot((0, 1, 0), 45), gen=rot((1, 2, 3), 35))[a["pose"]]
sh = np.zeros(3) if a["pose"] == "on" else np.array([.37, .21, .13])
if a["shift"]: sh = np.array([float(v) for v in a["shift"].split("/")])
t0 = time.time(); g = [float(v) for v in a["grade"].split("/")] if a["grade"] else []
S = anc.Space(B(0, 0, 0, Lr, Lr, Lr), sc, h, Q, sh * h, fields=a["fields"].split("+"), n=int(a["n"]), tie=a["tie"] == "1", eps=float(a["eps"]), rho=float(a["rho"]), grade=g, threads=int(a["threads"]), sub=float(a["sub"]), lift=a["lift"] == "1", dens=float(a["dens"]))
o = dict(a=a, unknowns=S.nd, film=S.nphi, per_row=S.K.nnz / S.nd, points=S.npts, t_build=time.time() - t0, vol=S.vol); print(o, flush=True)
if a["job"] == "null":
    w, r, nl, e, rl = slv.dense(S); w = np.sort(w); k = int((w < 1e-11).sum()); o['rank_scalars'] = rl
    o.update(count=k, rank_list=int(r), listed=nl, list_energy=float(e), below=[int((w < t).sum()) for t in (1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)], top_null=float(w[k - 1]) if k else 0, next=[float(v) for v in w[k:k + 5]], at_rank=[float(v) for v in w[max(0, r - 2):r + 3]])
if a["job"] in ("force", "both"):
    E, res = slv.direct(S); o.update(E=E.tolist(), res=res, diag=np.diag(E).tolist())
if a["job"] == "sparse":
    E, res = slv.sparse_direct(S); o.update(E=E.tolist(), res=res, diag=np.diag(E).tolist())
if a["job"] in ("step", "both"):
    t1 = time.time(); V = slv.Solver(S, wide=int(a["wide"]), stride=int(a["stride"]), f4=a["f4"] == "1", coarse=a["coarse"] == "1"); o.update(t_setup=time.time() - t1, patches=V.npatch, big=V.big, bad=V.bad, listed=V.listed, nc=getattr(V, "nc", 0)); o["runs"] = {}; print("setup", time.time() - t1, flush=True)
    for m in a["loads"].split(","):
        if m == "r": b = S.K @ np.random.default_rng(1).normal(size=S.nd)
        else: b = S.b[:, int(m)]
        t1 = time.time(); x, it, lo, hi, hist = V.cg(b, float(a["tol"]), int(a["most"])); o["runs"][m] = dict(it=it, lo=lo, hi=hi, cond=hi / lo, last=hist[-1], t=time.time() - t1, E=None if m == "r" else float(S.E0[int(m), int(m)] - b @ x)); print(m, o["runs"][m], flush=True)
o["mem"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576; o["t"] = time.time() - t0
json.dump(o, open(sys.argv[1], "w")); print({k: v for k, v in o.items() if k not in ("E", "a")})
