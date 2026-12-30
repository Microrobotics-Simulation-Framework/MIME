"""resid.py add|rule asis|full SCRIPT args: runs run9.py or long.py with R9ADD's own march (add) or the new rule, prints the residual of EVERY linear solve; full: the same matrices with full row pivoting"""
import sys, runpy, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, two, rule
which, piv = sys.argv[1:3]; log = []; old = two.factor
def factor(A, sym=True):
    if piv == 'asis': F = old(A, sym)
    else:
        g = A.diagonal(); k = np.flatnonzero(g > 0); d = g[k]**-.5; L = sla.splu((sp.diags(d) @ A[k][:, k] @ sp.diags(d)).tocsc(), permc_spec='COLAMD', diag_pivot_thresh=1.)
        def F(b): x = np.zeros(len(g)); x[k] = d * L.solve(d * b[k]); return x
    g = A.diagonal(); e = np.where(g > 0, np.abs(g), 1.)**-.5; nB = abs(sp.diags(e) @ A @ sp.diags(e)).sum(1).max()
    def go(b): x = F(b); r = np.linalg.norm(e * (A @ x - b)); n = np.linalg.norm(e * b); log.append((sym, r / max(n, 1e-300), r / max(n + nB * np.linalg.norm(x / e), 1e-300), np.linalg.norm(x / e) / max(n, 1e-300))); return x
    return go
two.factor = rule.factor = factor
if which == 'add': rule.march = two.march
sys.argv = sys.argv[3:]; runpy.run_path(sys.argv[0], run_name='__main__')
print('RESID', which, piv, ' '.join(sys.argv))
for s in (False, True):
    q = np.array([v[1:] for v in log if v[0] == s]); print('  carrying' if not s else '  symmetric', len(q), 'solves; worst residual / right side %.1e, backward error %.1e, solution / right side %.1e' % tuple(q.max(0)), '| each:', ' '.join('%.0e' % v for v in q[:, 0]), flush=True)
