"""python run1.py OUT key=value: lean list, one pose; direct answer; solvers named in solvers= (P patches, G levels, Gf + film first, S<t> spectral)."""
import sys, json, time, resource
import numpy as np
import leanm, sol
a = dict(scene="straight", h="1", al="0", fields="ap", nlay="", small="", solvers="P,Gf,S.1", ntet="2", n="6", off="0,0,0", nang="48", patch="cell", most="400")
a.update(q.split("=", 1) for q in sys.argv[2:])
num = lambda t: tuple(float(v) for v in t.split(","))
out = dict(args=a, rows=[])
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
def say(o): out["rows"].append(o); json.dump(out, open(sys.argv[1], "w")); print({k: (float("%.4g" % v) if isinstance(v, float) else v) for k, v in o.items() if k != "lam"}, flush=True)
p = leanm.problem(a["scene"], float(a["h"]), float(a["al"]), a["fields"], int(a["nlay"]) if a["nlay"] else None, num(a["off"]), n=int(a["n"]), ntet=int(a["ntet"]), nang=int(a["nang"]), small=num(a["small"]) if a["small"] else None)
M = sol.Mat(p["E"], p["nf"], p["B"]); p["E"] = None; t = time.time(); D = sol.Direct(M.A); xd = D(M.B, 4); td = time.time() - t
F = np.diag(p["S0"]) - np.einsum("ij,ij->j", M.B[:, :6], xd[:, :6])
say(dict(solver="direct", n=M.n, cells=len(M.ids), matrix=(M.A.nnz + M.n) // 2, factor=D.nnz, flop=D.flop, sec=td, t_asm=p["t_asm"], points=int(p["points"]), layers=[float(v) for v in p["layers"]], force=F.tolist(), resid=float(np.abs(M.B - M.A @ xd).max() / np.abs(M.B).max()), mem=peak()))
D.p.free_memory(everything=True); del D
fld, com, place = (p[k][M.use] for k in ("fld", "com", "place")); film = p["fields"].index("p") if "p" in p["fields"] else -1
def sets(kind, fld, place): return M.ids if kind == "cell" else sol.boxes(place, int(kind[1]), int(kind[2:] or 1))
P0 = {}
def patches(kind):
    if kind not in P0: P0.clear(); P0[kind] = sol.Patches(M.A, sets(kind, fld, place))
    return P0[kind]
for name in a["solvers"].split(","):
    kind = a["patch"]
    if ":" in name: name, kind = name.split(":")
    t = time.time(); S = patches(kind); o = dict(solver=name, patch=kind, npatch=len(S.sets), wide=int(max(len(q) for q in S.sets)), stored=S.stored); mult = 2 * S.mult + 3 * M.A.nnz
    if name[0] in "PG":
        c = None
        if name[0] == "G":                                      # levels: matrices by exact sums, coarsest whole
            st = []; A = M.A; sc = M.s; f, k, q, g = fld, com, place, p["g"]
            while True:
                Z, g, f, k, q = sol.splines(p, None, sc, g, f, k, q, film); C = (Z.T @ (A @ Z)).tocsr(); d = np.maximum(C.diagonal(), 1e-300); s = 1 / np.sqrt(d); import scipy.sparse as sp
                C = (sp.diags(s) @ C @ sp.diags(s) + 1e-13 * sp.eye(len(d))).tocsr(); Z = (Z @ sp.diags(s)).tocsr(); st.append((Z, C, f, q)); sc = 1 / s * 0 + 1.; sc = s; A = C
                # the next level sums unscaled functions: function = scaled / s
                if len(d) < 2500 or max(g) <= 5: break
            o["levels"] = [z[1].shape[0] for z in st]
            class Whole:
                def __init__(s, C): s.D = sol.Direct(C)
                def __call__(s, r): return s.D(r)
            c = Whole(st[-1][1]); o["coarse_factor"] = c.D.nnz; mult += 2 * c.D.nnz
            for i in range(len(st) - 1, -1, -1):
                Z = st[i][0]; inner = c; c = (lambda r, Z=Z, inner=inner: Z @ inner(Z.T @ r))
                mult += 2 * Z.nnz
                if i:
                    PC = sol.Patches(st[i - 1][1], sol.boxes(st[i - 1][3], int(kind[1]) if kind[0] == "v" else 2)); o["stored"] += PC.stored + st[i - 1][1].nnz // 2; mult += 2 * PC.mult + 3 * st[i - 1][1].nnz; c = sol.Level(st[i - 1][1], PC, c)
        W = sol.Level(M.A, S, c)
        if "f" in name and film >= 0: i = np.flatnonzero(fld == film); W = sol.Film(M.A, i, W); o["film"] = len(i); o["stored"] += W.stored; mult += 4 * W.stored
        if "s" in name: W = sol.Family(M.A, sol.scalars(M.s, p["g"], fld, com, place, film), W); o["family"] = W.n; o["stored"] += W.stored; mult += 4 * W.stored
    else:
        tau = float(name[1:]); Z, lam = sol.spectral(M, tau); C = sol.Coarse(M.A, Z); W = sol.Level(M.A, S, C)
        l = np.concatenate(lam); o.update(coarse=C.n, coarse_nnz=C.C.nnz // 2, coarse_factor=C.D.nnz, coarse_flop=C.D.flop, transfer=Z.nnz, count={str(t): int((l < t).sum()) for t in (1e-3, 1e-2, .03, .1, .3)}, percell=int(max((q < tau).sum() for q in lam))); o["stored"] += C.D.nnz + Z.nnz; mult += 2 * C.D.nnz + 2 * Z.nnz
    o["setup"] = time.time() - t; t = time.time(); r = sol.cg(M.A, M.B, W, p["S0"], xd, int(a["most"])); o.update(r); o["mult"] = mult; o["sec"] = time.time() - t; o["mem"] = peak(); say(o)
