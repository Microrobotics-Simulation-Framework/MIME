"""python run2.py OUT key=value: list of 122 functions a cell, one pose, six motions: direct answer, then patches 2 x 2 x 2 cells + glued cells
(two cells wide, solved whole), film part whole first. drop: kinds left out (L layers, F film, G direction shapes, T slope shapes)."""
import sys, json, time, os, math, itertools, resource
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
a = dict(scene="straight", h="1", al="0", drop="", small="", n="7", solvers="P,Gf",rad="", most="400", org="0,0,0", ridge="1e-13")
a.update(q.split("=", 1) for q in sys.argv[2:])
import mv3, scenes, sol
mv3.OPT["ridge"] = float(a["ridge"]); NF, NS, NT = mv3.NF, mv3.NS, mv3.NT; num = lambda q: np.array([float(v) for v in q.split(",")])
S = scenes.scene(a["scene"] + "-mid-b"); r, b = S["room"], S["body"]; c, R = scenes.pose(S, .025); h, al = float(a["h"]), float(a["al"])
if a["small"]: r = dict(kind="box", lo=(0, 0, 0), hi=tuple(num(a["small"]))); c = num(a["small"]) / 2 + np.array([-.075, .07, -.1])
if a["rad"]: c = np.array([3.02, 3.05, 2.94]); r = dict(kind="ball", cen=(3., 3., 3.), rad=float(a["rad"]))
sc = mv3.Scene(("box", r["hi"]) if r["kind"] == "box" else ("ball", r["cen"], r["rad"]), ("box", b["half"]) if b["kind"] == "box" else ("ball", b["rad"]))
out = dict(args=a, rows=[]); peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
def say(o): out["rows"].append(o); json.dump(out, open(sys.argv[1], "w")); print({k: (float("%.4g" % v) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
s = mv3.System(sc, h, num(a["org"]), c, R, al, None, int(a["n"])); nc = len(s.cells); s.pts = None
kind = np.zeros(NF, "U1"); q = np.array(["B"] + ["G"] * 3 + ["Z"] + ["G"] * 3 + ["T"] * 4 + ["L"])[mv3.SF]
for k in range(3): kind[k * NS:(k + 1) * NS] = q
kind[3 * NS:] = "F"; keep = ~np.isin(kind, list(a["drop"]))
d = np.array([np.diag(s.K[s.at[i, 0]]) for i in range(nc)]); t = np.where((d > 1e-28 * d.max()) & keep, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.)
s.ptr = np.concatenate([[0], np.cumsum((s.nbr >= 0).sum(1))]); s.col = s.nbr[s.nbr >= 0]
for i in range(nc): e = slice(s.ptr[i], s.ptr[i + 1]); s.K[e] *= t[i][:, None] * t[s.col[e]][:, None, :]; s.K[s.ptr[i]][np.diag_indices(NF)] += mv3.OPT["ridge"] + (t[i] == 0)
n = nc * NF; B = (s.b * t[:, :, None])[:, :, :6].reshape(n, 6)
class Mat:
    shape = (n, n)
    def __matmul__(o, x): return s.times(np.ascontiguousarray(x.reshape(nc, NF, -1))).reshape(n, -1)
A = Mat(); t0 = time.time(); D = mv3.Direct(s.K, s.ptr, s.col); f = lambda r: D(np.ascontiguousarray(r.reshape(nc, NF, -1))).reshape(n, -1); xd = f(B)
for _ in range(4): xd = xd + f(B - A @ xd)
S0 = s.e0[:6, :6]; F = np.diag(S0) - np.einsum("ij,ij->j", B, xd); say(dict(solver="direct", n=int((t > 0).sum()), cells=nc, matrix=len(s.K) * NF * NF, factor=int(D.fill), gflop=D.gflop, sec=time.time() - t0, t_asm=s.t_asm, points=s.np, force=F.tolist(), resid=float(abs(B - A @ xd).max() / abs(B).max()), mem=peak()))
D.free(); del D
def block(i, j):
    k = mv3.OI.get(tuple(np.subtract(s.cells[j], s.cells[i])))
    if k is not None: return s.K[s.at[i, k]] if s.at[i, k] >= 0 else None
    k = mv3.OI.get(tuple(np.subtract(s.cells[i], s.cells[j]))); return s.K[s.at[j, k]].T if k is not None and s.at[j, k] >= 0 else None
def dense(I):
    M = np.zeros((len(I) * NF,) * 2)
    for u, i in enumerate(I):
        for v, j in enumerate(I):
            g = block(i, j)
            if g is not None: M[u * NF:(u + 1) * NF, v * NF:(v + 1) * NF] = g
    return M
# patches
lo = np.min(s.cells, 0); hi = np.max(s.cells, 0); sets = []
for P in itertools.product(*[range(l, max(l + 1, g)) for l, g in zip(lo, hi)]):
    I = [s.ix[tuple(np.add(P, o))] for o in itertools.product((0, 1), repeat=3) if tuple(np.add(P, o)) in s.ix]
    if I: sets.append(I)
class Pat:
    def __init__(o):
        o.q, o.i = [], []
        for I in sets:
            g = (np.array(I)[:, None] * NF + np.arange(NF)).ravel(); g_ = t.ravel()[g] > 0; M = dense(I)[np.ix_(g_, g_)]; M[np.diag_indices(len(M))] += 1e-12; o.q.append(g[g_])
            try: w = sl.cho_factor(M, lower=True, overwrite_a=True)
            except np.linalg.LinAlgError: M = dense(I)[np.ix_(g_, g_)]; M[np.diag_indices(len(M))] += 1e-9; w = sl.cho_factor(M, lower=True)
            o.i.append(sl.cho_solve(w, np.eye(len(M))).astype(np.float64))
        o.stored = sum(len(q) * (len(q) + 1) // 2 for q in o.q); o.mult = sum(len(q) ** 2 for q in o.q)
    def __call__(o, r):
        z = np.zeros_like(r)
        for q, i in zip(o.q, o.i): z[q] += i @ r[q]
        return z
class Glue:
    """cells glued two by two in each direction, all functions, solved whole"""
    def __init__(o, more=False):
        key = {}; I = np.array([key.setdefault(tuple(v // 2 for v in c), len(key)) for c in s.cells]); m = len(key); E = np.array(mv3.MON); ns = NS; o.Z = np.zeros((nc, NF, NF))
        for i, c in enumerate(s.cells):
            dl = np.array(c) % 2 - .5; T = np.array([[np.prod([math.comb(e[k], g[k]) * dl[k] ** (e[k] - g[k]) if g[k] <= e[k] else 0. for k in range(3)]) for e in E] for g in E]); Z = np.zeros((NF, NF))   # T[g, e]
            W = np.where(mv3.SF[:, None] == mv3.SF[None], T[np.ix_(mv3.SE, mv3.SE)], 0.)
            for k in range(3): Z[k * ns:(k + 1) * ns, k * ns:(k + 1) * ns] = W
            Z[3 * ns:, 3 * ns:] = T; Z = Z * keep[:, None] * keep; u = t[i] > 0; Z[u] /= t[i][u][:, None]; Z[~u] = 0; o.Z[i] = Z
        C = np.zeros((m * NF, m * NF)); o.I = I; o.m = m
        for i in range(nc):
            for e in range(s.ptr[i], s.ptr[i + 1]):
                j = s.col[e]; G = o.Z[i].T @ s.K[e] @ o.Z[j]; u, v = I[i] * NF, I[j] * NF; C[u:u + NF, v:v + NF] += G
                if j != i: C[v:v + NF, u:u + NF] += G.T
        d = np.diag(C); o.s = np.where(d > 1e-26 * d.max(), 1 / np.sqrt(np.maximum(d, 1e-300)), 0); C = C * o.s[:, None] * o.s; C[np.diag_indices(len(C))] += 1e-12 + (o.s == 0); o.key = key
        if more: o.f = None; o.lower = Lower(C, o.s, key); o.stored = o.lower.stored; o.n = int((o.s > 0).sum()); return
        o.f = sl.cho_factor(C, lower=True, overwrite_a=True); o.stored = len(C) * (len(C) + 1) // 2; o.n = int((o.s > 0).sum())
    def __call__(o, r):
        g = np.zeros((o.m, NF, r.shape[1])); np.add.at(g, o.I, np.einsum("ikl,ikm->ilm", o.Z, r.reshape(nc, NF, -1))); g = o.s[:, None] * g.reshape(o.m * NF, -1); y = o.s[:, None] * (o.lower(g) if o.f is None else sl.cho_solve(o.f, g)); return np.einsum("ikl,ilm->ikm", o.Z, y.reshape(o.m, NF, -1)[o.I]).reshape(n, -1)
class Lower:
    """the glued level with its own cycle: film part whole, patches 2 x 2 x 2, cells glued once more and solved whole"""
    def __init__(o, C, sc, key):
        cs = [np.array(k) for k in key]; at = {k: i for i, k in enumerate(key)}; m = len(cs); k2 = {}; I = np.array([k2.setdefault(tuple(c // 2), len(k2)) for c in cs]); E = np.array(mv3.MON); ns = NS; Z = np.zeros((m * NF, len(k2) * NF)); q, inv = [], []
        for i, c in enumerate(cs):
            dl = c % 2 - .5; T = np.array([[np.prod([math.comb(e[k], g[k]) * dl[k] ** (e[k] - g[k]) if g[k] <= e[k] else 0. for k in range(3)]) for e in E] for g in E]); z = np.zeros((NF, NF)); W = np.where(mv3.SF[:, None] == mv3.SF[None], T[np.ix_(mv3.SE, mv3.SE)], 0.)
            for k in range(3): z[k * ns:(k + 1) * ns, k * ns:(k + 1) * ns] = W
            z[3 * ns:, 3 * ns:] = T; z = z * keep[:, None] * keep; u = sc[i * NF:(i + 1) * NF]; z[u > 0] /= u[u > 0][:, None]; z[u == 0] = 0; Z[i * NF:(i + 1) * NF, I[i] * NF:(I[i] + 1) * NF] = z
        G = Z.T @ (C @ Z); d = np.diag(G); w = np.where(d > 1e-26 * d.max(), 1 / np.sqrt(np.maximum(d, 1e-300)), 0); G = G * w[:, None] * w; G[np.diag_indices(len(G))] += 1e-12 + (w == 0); Z *= w; F2 = sl.cho_factor(G, lower=True); top = lambda r: Z @ sl.cho_solve(F2, Z.T @ r)
        a, b = np.min(cs, 0), np.max(cs, 0)
        for P in itertools.product(*[range(l, max(l + 1, g)) for l, g in zip(a, b)]):
            J = [at[tuple(np.add(P, x))] for x in itertools.product((0, 1), repeat=3) if tuple(np.add(P, x)) in at]
            if J: g = (np.array(J)[:, None] * NF + np.arange(NF)).ravel(); g = g[sc[g] > 0]; M = C[np.ix_(g, g)] + 1e-12 * np.eye(len(g)); q.append(g); inv.append(np.linalg.inv(M))
        def pat(r):
            z = np.zeros_like(r)
            for g, i in zip(q, inv): z[g] += i @ r[g]
            return z
        W = sol.Level(C, pat, top); f = (np.arange(m)[:, None] * NF + np.arange(3 * NS, NF)).ravel(); fc = sl.cho_factor(C[np.ix_(f, f)], lower=True)
        def ex(r): z = np.zeros_like(r); z[f] = sl.cho_solve(fc, r[f]); return z
        def go(r):
            if "F" in a_drop: return W(r)
            z = ex(r); z = z + W(r - C @ z); return z + ex(r - C @ z)
        o.go = go; o.stored = len(G) ** 2 // 2 + sum(len(g) ** 2 // 2 for g in q) + len(f) ** 2 // 2; o.sizes = [m, len(k2)]
    def __call__(o, r): return o.go(r)
a_drop = a["drop"]
class Film:
    def __init__(o, inner):
        k = 3 * NS; I, J, V = [], [], []; g = np.arange(20)
        for i in range(nc):
            for e in range(s.ptr[i], s.ptr[i + 1]):
                j = s.col[e]; M = s.K[e][k:, k:]; I.append(np.repeat(i * 20 + g, 20)); J.append(np.tile(j * 20 + g, 20)); V.append(M.ravel())
                if j != i: I.append(J[-1]); J.append(I[-2]); V.append(M.ravel())
        C = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J)))) + 1e-12 * sp.eye(nc * 20); o.D = sol.Direct(C.tocsr()); o.M = inner; o.stored = o.D.nnz
    def ex(o, r): z = np.zeros((nc, NF, r.shape[1])); z[:, 3 * NS:] = o.D(r.reshape(nc, NF, -1)[:, 3 * NS:].reshape(nc * 20, -1)).reshape(nc, 20, -1); return z.reshape(n, -1)
    def __call__(o, r): z = o.ex(r); y = o.M(r - A @ z); z = z + y; return z + o.ex(r - A @ z)
t0 = time.time(); Pa = Pat(); tp = time.time() - t0; C = None
for name in a["solvers"].split(","):
    t0 = time.time(); o = dict(solver=name, npatch=len(sets), wide=int(max(len(q) for q in Pa.q)), stored=Pa.stored)
    if name[0] == "G": C = Glue("3" in name)
    if name[0] == "G": o.update(coarse=C.n, coarse_factor=C.stored, three=getattr(getattr(C, "lower", None), "sizes", None)); o["stored"] += C.stored
    W = sol.Level(A, Pa, C if name[0] == "G" else None)
    if "f" in name and "F" not in a["drop"]: W = Film(W); o["film_factor"] = W.stored; o["stored"] += W.stored
    o["setup"] = time.time() - t0 + tp; t0 = time.time(); o.update(sol.cg(A, B, W, S0, xd, int(a["most"]))); o["mult"] = 2 * Pa.mult + 3 * 2 * len(s.K) * NF * NF + (2 * C.stored if name[0] == "G" else 0) + 4 * o.get("film_factor", 0); o["sec"] = time.time() - t0; o["mem"] = peak(); say(o)
