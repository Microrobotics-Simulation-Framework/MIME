"""python run.py OUT key=value ...: one scene at one instant, one JSON."""
import sys, json, time, resource, os
for v in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "4")
import numpy as np, numba as nb
import form, pre
import ctypes, glob


def lim(n):
    """threads of the matrix products"""
    for p in glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "*.libs", "*openblas*")):
        l = ctypes.CDLL(p)
        for q in ("scipy_openblas_set_num_threads64_", "openblas_set_num_threads64_", "openblas_set_num_threads", "scipy_openblas_set_num_threads"):
            if hasattr(l, q): getattr(l, q)(n)


a = dict(scene="t", h="1", al="0", n="5", tie="1", turn="0", eps="1e-7", ridge="1e-9", by="place", wide="3", stride="2", sub=".5", most="60", threads="4", list="2", steps="1", gap="", more="5", hole="0", nul="0")
for t in sys.argv[2:]: k, v = t.split("="); assert k in a, k; a[k] = v
h, al = float(a["h"]), float(a["al"]); L = [min(al ** -.5, h / 16) if al > 0 else h / 16]
while 4 * L[-1] <= .5 * h * (1 + 1e-9): L.append(4 * L[-1])
B = lambda c, s: [c[0] - s[0], c[1] - s[1], c[2] - s[2], c[0] + s[0], c[1] + s[1], c[2] + s[2]]
R3 = [0, 0, 0, 3, 3, 3]; g = float(a["gap"] or .02)
room, sol = dict(
    t=(R3, [[B((1.46, 1.54, 1.42), (.6, .45, .4))]]), q=(R3, [[B((1.46, 1.54, .25 + float(a["gap"] or .1)), (.6, .45, .25))]]),
    two=(R3, [[B((1.1 - g / 2, 1.54, 1.42), (.35, .45, .4))], [B((1.8 + g / 2, 1.44, 1.52), (.35, .5, .35))]]),
    long=([0, 0, 0, 12, 3, 3], [[B((2.46, 1.54, 1.42), (.6, .45, .4))]]),
    sheet=(R3, [[B((1.46, 1.54, 1.42), (1., .9, .01))]]),
    rod=(R3, [[B((1.46, 1.54, 1.42), (.75, .03, .03))]]),
    ring=(R3, [[[.71, .74, 1.22, 2.21, 1.14, 1.62], [.71, 1.84, 1.22, 2.21, 2.24, 1.62], [.71, 1.14, 1.22, 1.11, 1.84, 1.62], [1.81, 1.14, 1.22, 2.21, 1.84, 1.62]]]))[a["scene"]]


def rot(ax, deg): v = np.array(ax, float); v /= np.linalg.norm(v); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); t = np.radians(deg); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


Q = np.eye(3) if a["turn"] == "0" else rot((1, 2, 3), float(a["turn"])); T = {}; t0 = time.time()
fields = ["chi"] if a["list"] == "p" else ["chi", "lay0"] + sum([[f"lay{b}c", f"film{b}c"] for b in range(1, len(sol) + 1)], [])
lim(1); S = form.Space(room, sol, h, Q, fields=fields, n=int(a["n"]), tie=a["tie"] == "1", eps=float(a["eps"]), rho=al, grade=[4 * l for l in L if 4 * l < h], threads=int(a["threads"]), sub=float(a["sub"]), Ls=L, lam=L[0], most=1000, hole=(1.46, 1.49, .35) if a["hole"] == "1" else None)
T["build"] = time.time() - t0; lim(4); o = dict(a=a, Ls=L, unknowns=S.nd, film=S.nphi, nnz=int(S.K.nnz), points=S.npts, vol=float(S.vol)); print(o, T, flush=True)
t1 = time.time(); X, o["res"] = pre.direct(S, int(a["more"])); T["direct"] = time.time() - t1; E = S.E0 - S.b.T @ X; E = (E + E.T) / 2; en = np.diag(E); o["E"] = E.tolist(); o["diag"] = en.tolist(); print(np.round(en, 3), o["res"], T, flush=True)
if a["hole"] == "1": e7 = E[:6, :6] - np.outer(E[:6, 6], E[6, :6]) / E[6, 6]; o["hole"] = np.diag(e7).tolist(); print("with the number of the hole", np.round(np.diag(e7), 3), flush=True)
if a["steps"] == "1":
    t1 = time.time(); V = pre.Pre(S, int(a["wide"]), int(a["stride"]), float(a["ridge"]), a["by"], a["nul"] == "1"); T["setup"] = time.time() - t1; o.update(patches=len(V.p), big=V.big, nc=V.nc, nl=V.nl); print(T, o["patches"], V.big, V.nc, flush=True)
    t1 = time.time(); _, r = pre.solve(V, S, X, en, int(a["most"])); T["solve"] = time.time() - t1; o["run"] = r; print({k: v for k, v in r.items() if k != "hist"})
o["T"] = T; o["mem"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576; json.dump(o, open(sys.argv[1], "w")); print("mem", o["mem"], T)
