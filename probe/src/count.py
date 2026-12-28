"""python count.py OUT key=value: eigenvalues of the matrix scaled to unit diagonal against the list; where the small unlisted ones live."""
import sys, json, runpy
import numpy as np, scipy.linalg as sl
out = sys.argv[1]; sys.argv = ["run.py", "tmp.json"] + sys.argv[2:] + ["steps=0"]; g = runpy.run_path("run.py"); S, pre = g["S"], g["pre"]
Y, nl = pre.listed(S.K, S.null()[S.act]); d = np.sqrt(S.K.diagonal()); A = S.K.toarray() / d[:, None] / d[None]; Z = Y.toarray(); q, s, _ = np.linalg.svd(Z, full_matrices=False); q = q[:, s > 1e-9 * s[0]]; A += q @ q.T; w, v = sl.eigh(A, overwrite_a=True, check_finite=False)
o = dict(a=g["a"], nd=S.nd, listed=nl, rank=q.shape[1], small={t: int((w < float(t)).sum()) for t in ("1e-12", "1e-11", "1e-10", "1e-9", "1e-8", "1e-7", "1e-6", "1e-5", "1e-4")}, first=w[:12].tolist())
film = S.act >= S.nf * S.nl; F = np.where(film, (S.act - S.nf * S.nl) // S.na, S.act // S.nl); o["film_share"] = [float((v[film, i] ** 2).sum()) for i in range(12)]; o["kind"] = [[int(f), float((v[F == f, i] ** 2).sum())] for i in range(12) for f in [int(np.argmax(np.bincount(F, v[:, i] ** 2, S.nf)))]]; o["diag_low"] = np.sort(d ** 2)[:12].tolist(); o["diag_mid"] = float(np.median(d ** 2))
print(o); json.dump(o, open(out, "w"))
