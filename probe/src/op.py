"""op.py out.jsonl mode t [t ...]: least and largest eigenvalue of (cycle x K) on the kernel of the rows at parameters t of path.py.
mode: 'p' the path; 'p+' also the dense full spectrum of kern.spec (check); 's:<s>' side arm: lattice parallel to the wall, a wall strip of thickness s, gap 0.03"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, rigsys, kern, path
def least(s):
    Zg = s.kernel_sparse(); KZ = (s.K @ Zg).tocsr(); G = (Zg.T @ KZ).tocsc(); G = ((G + G.T) / 2).tocsc(); lu = spl.splu(G); m = G.shape[0]; KZt = KZ.T.tocsr()
    A = spl.LinearOperator((m, m), matvec=lambda x: KZt @ s.M(KZ @ x), dtype=float); Mi = spl.LinearOperator((m, m), matvec=lu.solve, dtype=float); Gop = spl.LinearOperator((m, m), matvec=lambda x: G @ x, dtype=float)
    v0 = np.random.default_rng(1).standard_normal(m); out = {}
    for which in ('SA', 'LA'):
        w, v = spl.eigsh(A, k=1, M=Gop, Minv=Mi, which=which, tol=1e-9, ncv=80, maxiter=20000, v0=v0); x = v[:, 0]; r = A @ x - w[0] * (G @ x); out[which] = (float(w[0]), float(np.linalg.norm(lu.solve(r)) / np.linalg.norm(x)))
    return m, out
def go(out, mode, t):
    t0 = time.time()
    if mode[0] == 's': sth = float(mode[2:]); g = 0.03; po = f"0.37:{(-sth) % 1.0!r}:0.0"; cid = f"disc:{g!r}"          # MISTAKE: this makes a wall row of thickness 1 - s, not s
    elif mode[0] == 'w': sth = float(mode[2:]); g = 0.03; po = f"0.37:{sth!r}:0.0"; cid = f"disc:{g!r}"                # the wall s above a lattice line: a strip of fluid of thickness s along the whole wall
    else: g = float(path.gap(t)); o = path.pose(t); po = f"{o[0]!r}:{o[1]!r}:{o[2]!r}"; cid = f"disc:{g!r}"
    p = rigsys.make(cid, po, 0, 1e-4, 10, 'none'); q = rigsys.RigSys(p); s = kern.Solver(q, q.patch); s.build(); ta = time.time() - t0
    if mode[0] in 'dw':                                                                                             # dense full-space spectrum only (kern.spec), no kernel basis
        w = s.spec(); o = dict(mode=mode, t=t, gap=g, pose=po, n=s.n, ker=int(s.gk), leaves=p.nleaf, i0=[int(v) for v in p.i0], tiny=float(p.pc.min()), h1=q.cen_['h1_faces'], h2=q.cen_['h2_cells'], h3=len(q.h3), nflag=len(s.flags), cdim=s.cdim, lo=float(w[0]), hi=float(w[-1]), low3=w[:3].tolist(), zero=float(s.zero), asym=float(s.asym), count=kern.steps(w[-1] / w[0]) if w[0] > 0 else -1, gstar=float(s.gstar), gcoarse=float(s.gcoarse), kres=float(s.kres), sec=round(time.time() - t0))
        open(out, 'a').write(json.dumps(o) + '\n'); print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items() if k not in ('pose',)}, flush=True); return
    m, e = least(s); lo, hi = e['SA'][0], e['LA'][0]
    o = dict(mode=mode, t=t, gap=g, pose=po, n=s.n, ker=m, leaves=p.nleaf, i0=[int(v) for v in p.i0], tiny=float(p.pc.min()), ncut=int((p.pc < 1 - 1e-9).sum()), h1=q.cen_['h1_faces'], h2=q.cen_['h2_cells'], h3=len(q.h3), nflag=len(s.flags), cdim=s.cdim, lo=lo, hi=hi, res_lo=e['SA'][1], res_hi=e['LA'][1], count=kern.steps(hi / lo) if lo > 0 else -1, kres=float(s.kres), tasm=round(ta, 1), teig=round(time.time() - t0 - ta, 1))
    if mode == 'p+': w = s.spec(); o.update(lo_dense=float(w[0]), hi_dense=float(w[-1]), ker_dense=int(s.gk), zero=float(s.zero))
    open(out, 'a').write(json.dumps(o) + '\n'); print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items() if k not in ('pose',)}, flush=True)
if __name__ == '__main__':
    for a in sys.argv[3:]:
        try: go(sys.argv[1], sys.argv[2], float(a))
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(mode=sys.argv[2], t=float(a), error=repr(E)[:300])) + '\n')
