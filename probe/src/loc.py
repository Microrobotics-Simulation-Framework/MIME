import sys, time, numpy as np, leanb, leanw, many
def err(R, Q):
    L = np.linalg.cholesky((Q+Q.T)/2); M = np.linalg.solve(L, np.linalg.solve(L, R).T); e = np.linalg.eigvalsh((M+M.T)/2)-1; return round(100*float(e[0]), 3), round(100*float(e[-1]), 3)
if __name__ == '__main__':
    P, r = many.geo(many.get('row', 2)); O = {}
    for nm, L, k in (('B', leanb, {}), ('W0', leanw, {}), ('w2', leanw, dict(win=2.)), ('w3', leanw, dict(win=3.)), ('w4', leanw, dict(win=4.)), ('w3 lift all', leanw, dict(win=3., lw=0))):
        t = time.time(); s = L.Space(P, r, (.37, .21), 1., **k); O[nm] = s.R(); print(nm, err(O[nm], O['B']), 'n', s.n, 'nnz', s.nnz, 'pts', s.npt, getattr(s, 'sec', ''), round(time.time()-t, 1), flush=True)
