"""Dense count of combinations with little flow: python eig.py OUT.json key=value ... (same keys as run.py). Listed ones apart; the rest: how many, how local, what they give to the force."""
import sys, json, time, numpy as np, scipy.linalg as sl
sys.argv[2:] = sys.argv[2:] + ["steps=0", "direct=0"]
import run, slv
S, o, a = run.S, run.o, run.a; Z, ok, e = slv.listed(S); d = 1 / np.sqrt(S.K.diagonal()); A = S.K.toarray() * d[:, None] * d[None]; t = time.time()
w = np.sort(sl.eigvalsh(A)); Y = Z.toarray() / d[:, None]; r = int(np.linalg.matrix_rank(Y, tol=1e-9)); q = sl.orth(Y[:, ok], rcond=1e-9)
A += q @ q.T; w2, v = sl.eigh(A, overwrite_a=True, driver="evd"); b = v.T @ (S.b * d[:, None]); E = np.diag(S.E0) - (b ** 2 / np.maximum(w2, 1e-13)[:, None]).sum(0)
ed = 10. ** np.arange(-16, 1); c = lambda x: [int((x < k).sum()) for k in ed]
o.update(a=a, listed=len(ok), good=int(ok.sum()), rank=r, below=ed.tolist(), count_all=c(w), count_unlisted=c(w2), least=w2[:5].tolist(), diag=E.tolist(), share=[[float(v_) for v_ in (b[w2 < k] ** 2 / np.maximum(w2[w2 < k], 1e-15)[:, None]).sum(0) / E] for k in ed])
# how local: P = projector on the unlisted ones under 1e-8; share of a row's square farther than r cells (largest direction) from its place
ids = S.act; nl = S.nf * S.nl; M = S.M; g = ids % M ** 3; pos = np.stack([g // M ** 2, g // M % M, g % M], 1) - .5; ph = ids >= nl; pos[ph] = S.ya[(ids[ph] - nl) % S.na] / S.h
for cut in (1e-10, 1e-8, 1e-6):
    N = v[:, w2 < cut]
    if N.shape[1] == 0: continue
    P = N @ N.T; far = np.abs(pos[:, None] - pos[None]).max(2); tot = (P ** 2).sum(); o["local%.0e" % cut] = [N.shape[1]] + [float((P[far > k] ** 2).sum() / tot) for k in (1., 1.5, 2., 2.5, 3., 4.)]
    # by kind of function
    fld = np.where(ph, (ids - nl) // S.na, ids // S.nl); o["byfield%.0e" % cut] = [round(float(np.diag(P)[fld == f].sum()), 1) for f in range(S.nf)] + [round(float(np.diag(P)[ph].sum()), 1)]
o["field"] = [[int(x), int(y), float(z), int(k)] for x, y, z, k in zip(S.ftyp, S.fsol, S.fL, S.ffc)]
json.dump(o, open(sys.argv[1], "w")); print({k: o[k] for k in o if k not in ("a", "share", "field")}, "eig s", time.time() - t)
