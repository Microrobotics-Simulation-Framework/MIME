"""score3.py out.jsonl fam:i ..: as score2.py; besides, sums of rows that nearly vanish (a room behind a narrow channel: its balance is the channel's flux alone)
stand as rows of their own at unit size, so the flux through the channel is held exactly. With `diag` first: the test of diag.py with this solve."""
import sys, json, numpy as np, scipy.sparse as sp
import score, score2
class Direct3(score2.Direct2):
    def __init__(s, R, G, eps=1e-10):
        w, Q = np.linalg.eigh((G @ G.T).toarray()); k = np.flatnonzero(w < 1e-7); W, val = [], []
        for j in k:
            g = G.T @ Q[:, j]; a = np.linalg.norm(g)
            if a > 1e-13: W.append(Q[:, j] / a); val.append(float(a))
        score2.LAST['weak_rows'] = val; print('weak sums of rows', val, 'exact ones', len(k) - len(val), flush=True); s.W = np.array(W).reshape(len(W), G.shape[0]); s.m0 = G.shape[0]; s.g0 = G
        super().__init__(R, sp.vstack([G, sp.csr_matrix(s.W @ G)]).tocsr() if len(W) else G, eps)
    def __call__(s, b, g=None, it=25): return super().__call__(b, None if g is None else np.vstack([g, s.W @ g]))
if __name__ == '__main__':
    a = sys.argv[2:]; score2.Direct2_ = score2.Direct2
    if a[0] == 'diag':
        import diag, rigs
        old = score2.Direct2; score2.Direct2 = Direct3
        for c in a[1:]:
            try: diag.go(sys.argv[1], c); print(score2.LAST, flush=True)
            except Exception as E: import traceback; traceback.print_exc()
    else:
        score.setup = score2.setup; score.Direct = Direct3
        for c in a:
            try: score.go(sys.argv[1], c); print('near', c, score2.LAST, flush=True)
            except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, error=repr(E)[:300])) + '\n')
