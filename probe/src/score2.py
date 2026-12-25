"""score2.py out.jsonl fam:i ..: score.py with a direct solve that also holds near-dependent combinations of functions.
Every set of functions living on the leaves round one function: singular values of its ROOT; directions under 1e-5 of the largest become unknowns of their own, at unit energy."""
import sys, json, numpy as np, scipy.sparse as sp
from pypardiso import PyPardisoSolver
import score, cnt
LAST = {}

def small(s, rel=1e-5):
    l = s.l; seen = set(); I, J, V, m, sv = [], [], [], 0, []
    for q in {tuple(a.tolist()) for a in s.lof}:
        if not any(s.dc.leaves[c].vol < .3 for c in q): continue
        C = l.inside([int(c) for c in q]); k = C.tobytes()
        if len(C) == 0 or k in seen: continue
        seen.add(k); A = s.R[s.rr(q)][:, C].toarray(); w = np.linalg.norm(A, axis=0); A = np.linalg.qr(A / w, mode='r') if len(A) > len(C) else A / w; _, d, Vt = np.linalg.svd(A)
        for j in np.flatnonzero(d < rel * d[0]):
            v = Vt[j] / w; v = v / np.linalg.norm(A @ Vt[j]); I.append(C); J.append(np.full(len(C), m)); V.append(v); m += 1; sv.append(float(d[j] / d[0]))
    return (sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (s.n, m)) if m else None), sv

class Direct2(score.Direct):
    def __init__(s, R, G, eps=1e-10):
        V, sv = small(CUR[0]); LAST['near'] = [len(sv), min(sv, default=None)]; print('near-dependent directions', LAST['near'], flush=True); s.V = V
        if V is None: return super().__init__(R, G, eps)
        s.R, s.RT, s.G, s.GT, s.n, s.m = R, R.T.tocsr(), G, G.T.tocsr(), R.shape[1], G.shape[0]; RV = (R @ V).tocsr(); GV = (G @ V).tocsr(); s.k = V.shape[1]; K = (s.RT @ R).tocsr()
        A = sp.bmat([[K + 1e-13 * sp.identity(s.n), s.RT @ RV], [RV.T @ R, RV.T @ RV + 1e-10 * sp.identity(s.k)]]); B = sp.hstack([G, GV]); M = sp.triu(sp.bmat([[A, B.T], [B, -eps * sp.identity(s.m)]]), format='csr'); M.sort_indices(); s.M = M; s.ps = PyPardisoSolver(mtype=-2)
        for i, v in {1: 1, 2: 2, 8: 2, 10: 13, 11: 1, 13: 1, 21: 1}.items(): s.ps.set_iparm(i, v)
        s.ps.factorize(M)
    def __call__(s, b, g=None, it=25):
        if s.V is None: return super().__call__(b, g)
        g = np.zeros((s.m, b.shape[1])) if g is None else g; x, p = np.zeros_like(b), np.zeros((s.m, b.shape[1])); y = np.zeros((s.k, b.shape[1])); RV = s.R @ s.V; Rx = np.zeros((s.R.shape[0], b.shape[1])); s.hist = []
        for k in range(it):                                         # the image R x is summed piece by piece, so small directions keep their digits
            r = b - s.RT @ Rx - s.GT @ p; z = s.ps.solve(s.M, np.asfortranarray(np.concatenate([r, s.V.T @ r, g - s.G @ x]))); a, c = z[:s.n], z[s.n:s.n + s.k]; d = a + s.V @ c; Rd = s.R @ a + RV @ c; x = x + d; Rx = Rx + Rd; p = p + z[s.n + s.k:]
            s.hist.append(float((np.linalg.norm(Rd, axis=0) / np.maximum(np.linalg.norm(Rx, axis=0), 1e-300)).max()))
            if k > 2 and (s.hist[-1] < 1e-14 or min(s.hist[-2:]) > .5 * min(s.hist[:-2])): break
        return x

CUR = [None]; old = score.setup
def setup(*a, **k): CUR[0] = old(*a, **k); return CUR[0]
if __name__ == '__main__':
    score.setup = setup; score.Direct = Direct2
    for c in sys.argv[2:]:
        try: score.go(sys.argv[1], c); print('near', c, LAST, flush=True)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, error=repr(E)[:300])) + '\n')
