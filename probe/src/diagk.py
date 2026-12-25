"""Diagnostic for compliant rows with tiny pieces: where the one-pass solve differs from the refined one."""
import sys, json
import numpy as np
import model
n = int(sys.argv[1]); lam = float(sys.argv[2]); gap = float(sys.argv[3]); kap = float(sys.argv[4])
geo = model.Geo(n, lam, gap)
Amat, rhs, info = model.build(geo, kap=kap)
blocks = model.nested_order(info)
F, st = model.factor(Amat, blocks)
nv = info["nv"]
def desc(g):
    if g < nv:
        d = info["dofs"][g]; return "v %s %s comp %d areas %s" % (d[0], list(map(int, d[1])), d[2], ["%.0e" % info["areas"][c] for c in d[3]])
    c, k = info["rows"][g - nv]; return "row %s k %d area %.0e" % (list(c), k, info["areas"][c])
Ald = Amat.astype(np.longdouble); bld = rhs.astype(np.longdouble)
x0 = model.solve(F, rhs)
x = x0.astype(np.longdouble)
for it in range(8):
    r = bld - Ald @ x
    x = x + model.solve(F, r.astype(float)).astype(np.longdouble)
    print(json.dumps(dict(it=it, E=float(np.longdouble(info["Egg"]) - bld @ x), rmax=float(np.max(np.abs(r))))))
dx = np.abs((x - x0).astype(float)); contrib = np.abs(rhs) * dx
for g in np.argsort(-contrib)[:8]:
    print(json.dumps(dict(what="largest change of rhs.x from first solve to refined", g=int(g), d=desc(int(g)), x=float(x[g]), dx=float(dx[g]), rhs=float(rhs[g]), contrib=float(contrib[g]), diag=float(Amat[g, g]))))
r0 = (bld - Ald @ x0.astype(np.longdouble)).astype(float)
for g in np.argsort(-np.abs(r0))[:5]:
    print(json.dumps(dict(what="largest residual of the first solve", g=int(g), d=desc(int(g)), r=float(r0[g]), rhs=float(rhs[g]), diag=float(Amat[g, g]))))
