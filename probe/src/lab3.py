"""lab3.py: helpers side by side. python lab3.py OUT.json SCENE POINT level [gap|-] [names]"""
import sys, json, time, numpy as np
import step as st; from lab import *; import lab2, squares as sq
from lab2 import coarse
if __name__ == '__main__':
    out, n, p, lev = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); gap = None if len(sys.argv) < 6 or sys.argv[5] == '-' else float(sys.argv[5]); L = Lab(n, p, lev, gap=gap); R = np.sort(np.concatenate([L.rest, L.parts[0]])); J = [touch(L, b) for b in range(1, L.F.nb)]
    t = time.perf_counter(); f = st.factor(L.A, True); t1 = time.perf_counter(); f(L.b); t2 = time.perf_counter(); f.free(); import scipy.sparse.linalg as sl
    dd = 1/np.sqrt(L.dia); hi = float(sl.eigsh(L.A.multiply(dd[:, None]).multiply(dd[None]).tocsr(), 1, which='LA', tol=1e-3, return_eigenvectors=False)[0]); lo = 1/float(sl.eigsh(sl.LinearOperator((L.n, L.n), lambda v: np.ravel(L.direct(np.ravel(v)/dd))/dd), 1, which='LA', tol=1e-3, return_eigenvectors=False)[0])
    o = dict(scene=n, point=p, level=lev, gap=gap, n=L.n, nnz=int(L.A.nnz), parts=[len(x) for x in L.parts], joint=[len(j) for j in J], direct=dict(made=t1-t, solve=t2-t1), condition_scaled=hi/lo); print(o, flush=True); info = {}
    def squares(h, r, c): pre, i = sq.squares(L, h, r, None if c is None else coarse(L, c)); info.update(i); return pre
    V = dict(plain=lambda: (lambda r: r/L.dia), own=lambda: additive(L, L.parts), own_sweep=lambda: sweep(L, [R]+L.parts[1:]), own_coarse=lambda: sweep(L, [R]+L.parts[1:], coarse(L, .5)), joint=lambda: additive(L, [R]+J), joint_sweep=lambda: sweep(L, [R]+J), squares=lambda: squares(.5*lev, 1., None), squares_coarse=lambda: squares(.5*lev, 1., .5*lev), squares_coarse05=lambda: squares(.5*lev, 1., .5))
    for k in (sys.argv[6].split(',') if len(sys.argv) > 6 else V):
        if k == 'squares_coarse05' and lev == 1: continue
        t = time.perf_counter(); info.clear(); pre = V[k](); m = time.perf_counter()-t; z = cg(L, pre, most=60000 if k == 'plain' else 8000, every=1 if k != 'plain' else 10); z['made'] = round(m, 3); z.update(info); o[k] = z; print('  %-16s' % k, {a: (v if not isinstance(v, tuple) else (v[0], '%.0e' % v[1], v[2])) for a, v in z.items()}, flush=True); json.dump(o, open(out, 'w'))
