"""python marchs.py OUT key=value: one scene marched with several solver stops side by side, each with its own old flow, beside the direct
march. Stop = true error of the step's flow in energy norm over the answer's. pre: G (film first, levels, cell patches), L<m> (whole factor of
an older pose, made anew every m steps). start: z (zero), c (last step), e (last two steps, straight on)."""
import sys, json, time, resource
import numpy as np, scipy.sparse as sp
import lean, fast, scenes, sol
from leanm import body
a = dict(scene="straight-dense-c", h="1", steps="30", runs="G:c:1e-4,G:c:1e-6,G:c:1e-8", ntet="2", n="6", most="300")
a.update(q.split("=", 1) for q in sys.argv[2:])
s = scenes.scene(a["scene"]); h = float(a["h"]); al = s["rho"] / s["dt"]; r = s["room"]; steps = int(a["steps"])
room = lean.Room(r["lo"], r["hi"]) if r["kind"] == "box" else lean.RoundRoom(r["cen"], r["rad"])
runs = [q.split(":") for q in a["runs"].split(",")]; nv = len(runs) + 1
m = lean.March(room, body(s, 0.), h, mu=1., rho=0., fields="ap", ntet=int(a["ntet"]), n=int(a["n"]), layers=lean.lengths(1., al, h, least=1 / 16))
m.step(body(s, 0.), None, V=np.concatenate(scenes.rate(s, 0.))); old = m.space; nf = old.nf
X = np.repeat(m.x[:, None], nv, 1); X1 = None; out = dict(args=a, layers=m.arg["layers"], rows=[])


def cellpart(new, c, x, w, uo):
    """as lean.local for one set of points, several old flows: uo (n, 3, nv)"""
    S, S1, S2, film, H, ids = new.fieldlists(c, x); b = bool(np.any(H[0])); ids = np.concatenate(ids + ([new.nf + np.arange(6)] if b else [])); q = np.sqrt(w)
    B, C = fast.rows((x - new.o) / new.h - np.array(c), new.h, S, S1, S2, film, H[1], H[2], q, 6 if b else 0)
    if b:
        U, G = new.rigid(x, H)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3; C[:, i, -6:] = U[i] * q[:, None]; B[:, i, -6:] = np.sqrt(2.) * G[i, i] * q[:, None]; B[:, 3 + i, -6:] = (G[j, k] + G[k, j]) * q[:, None]
    B, C = B.reshape(-1, B.shape[2]), C.reshape(-1, C.shape[2]); return ids, B.T @ B + al * C.T @ C, al * C.T @ (uo * q[:, None, None]).reshape(-1, uo.shape[2])


class Old:
    """whole factor of an older pose used for the present matrix"""
    def __init__(s, M): s.D = sol.Direct(M.A); s.use, s.sc = M.use, M.s
    def bind(s, M): s.k = np.searchsorted(s.use, M.use); s.k[s.k == len(s.use)] = 0; s.g = s.use[s.k] == M.use; s.n = len(s.use); s.r = M.s / s.sc[s.k]; return s
    def __call__(s, r):
        f = np.zeros((s.n, r.shape[1])); f[s.k[s.g]] = r[s.g] / s.r[s.g, None]; y = s.D(f); z = np.zeros_like(r); z[s.g] = y[s.k[s.g]] / s.r[s.g, None]; z[~s.g] = r[~s.g]; return z


lag = {}
for i in range(1, steps + 1):
    t = i * s["dt"]; V = np.concatenate(scenes.rate(s, t)); new = lean.Space(room, body(s, t), **m.arg); m.cache = {}; E = []; rhs = np.zeros((new.n, nv)); KRV = np.zeros(nf); fv = np.zeros((6, nv)); t0 = time.time(); KR = np.zeros((nf, 6)); S0 = np.zeros((6, 6))
    for c, x, w, inb, far in m.points(new, old):
        x, w = x[~inb], w[~inb]
        for j in range(0, len(x), 1500):
            y, v = x[j:j + 1500], w[j:j + 1500]; uo = np.stack([old.velocity(c, y, X[:, q]) for q in range(nv)], 2); ids, A, b = cellpart(new, c, y, v, uo); g = ids < nf; rhs[ids] += b
            if (~g).any(): KR[ids[g]] += A[np.ix_(g, ~g)]; S0 += A[np.ix_(~g, ~g)]
            E.append((ids[g], A[np.ix_(g, g)]))
    # one matrix a cell set: join pieces with equal ids for the patches
    J = {}
    for ids, A in E:
        k = ids.tobytes()
        if k in J: J[k][1][:] += A
        else: J[k] = [ids, A.copy()]
    B = rhs[:nf] - (KR @ V)[:, None]; M = sol.Mat(list(J.values()), nf, B); D = sol.Direct(M.A); xd = D(M.B, 4); norm = np.sqrt(np.einsum("ij,ij->j", xd, M.B))
    f = lambda x: (S0 @ V)[:, None] - rhs[nf:] + KR[M.use].T @ (M.s[:, None] * x); row = dict(t=t, n=M.n, F=f(xd)[:, 0].tolist(), runs=[]); Y = np.zeros((nf + 6, nv)); Y[nf:] = V[:, None]; Y[M.use, 0] = M.s * xd[:, 0]; G = None
    for q, (pre, st, tol) in enumerate(runs, 1):
        if pre == "G":
            if G is None:
                big = [u for u in M.ids]; S = sol.Patches(M.A, big); fld = M.use // new.m; film = 3 * 1       # field a: 3 blocks, then the film scalar
                p = np.flatnonzero(fld == 3); G = sol.Film(M.A, p, sol.Level(M.A, S, None))
            W = G
        else:
            e = int(pre[1:])
            if (i - 1) % e == 0 or pre not in lag: lag[pre] = lag["new"] if lag.get("at") == i else Old(M); lag["new"] = lag[pre]; lag["at"] = i
            W = lag[pre].bind(M) if (i - 1) % e else (lambda r: D(r))
        x = np.zeros((M.n, 1))
        if st != "z": x[:, 0] = X[M.use, q] / M.s
        if st == "e" and X1 is not None: x[:, 0] = (2 * X[M.use, q] - X1[M.use, q]) / M.s
        b = M.B[:, q:q + 1]; r_ = b - M.A @ x; z = W(r_); p_ = z.copy(); rz = float((r_ * z).sum()); en = lambda: float(np.sqrt(max(((xd[:, q:q + 1] - x) * (M.A @ (xd[:, q:q + 1] - x))).sum(), 0)) / norm[q]); e0 = en(); k = 0; tol = float(tol)
        ek = e0
        while ek > tol and k < int(a["most"]):
            Ap = M.A @ p_; al_ = rz / float((p_ * Ap).sum()); x += al_ * p_; r_ -= al_ * Ap; z = W(r_); rn = float((r_ * z).sum()); p_ = z + rn / rz * p_; rz = rn; k += 1; ek = en()
        Y[M.use, q] = M.s * x[:, 0]; d = Y[M.use, q] / M.s - xd[:, 0]
        row["runs"].append(dict(steps=k, start=e0, end=ek, F=f(x)[:, 0 if x.shape[1] == 1 and False else q].tolist() if False else ((S0 @ V) - rhs[nf:, q] + KR[M.use].T @ (M.s * x[:, 0])).tolist(), drift=float(np.sqrt(d @ (M.A @ d)) / norm[0])))
    X1, X, old = X, Y, new; D.p.free_memory(everything=True); row["sec"] = time.time() - t0; row["mem"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; out["rows"].append(row); json.dump(out, open(sys.argv[1], "w"))
    F0 = np.array(row["F"]); print(i, "F %.5g" % F0[0], "n", M.n, *["%d/%.0e/f%.1e/d%.1e" % (u["steps"], u["start"], abs(u["F"][0] / F0[0] - 1), u["drift"]) for u in row["runs"]], "sec %.0f mem %.1f" % (row["sec"], row["mem"]), flush=True)
