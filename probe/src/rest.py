"""rest.py LEVEL key=value ... [names]: R10MX2's scenes at rest and with inertia against its references: % on the three motions of the first body"""
import sys, json, time, numpy as np, scipy.sparse as sp, form as fo, step as st
def resist(F, q, a=0., theta=None, degree=None):
    c = F.place(q); pc = F.pieces(c, theta, degree); M, K, _ = F.sums(c, pc, 3 if a else 2); Mw, Kw = F.weakm(c); A = K+F.eps*Kw
    if a: A = A+a*(M+F.eps*Mw)
    m = len(F.told); x, r = st.told_solve(A.tocsr(), np.zeros((F.n, m)), F.told, np.eye(m), True); return r, pc, A, x
if __name__ == '__main__':
    o = dict(z.split('=') for z in sys.argv[1:]); lv = float(o.pop('level', 1)); pick = o.pop('pick', ''); amax = float(o.pop('amax', 0)); th = float(o.pop('theta', 1)); dg = int(o.pop('degree', 10)); kw = {k: float(v) if '.' in v else int(v) for k, v in o.items()}
    for z in json.load(open('rest_ref.json')):
        name = ' '.join('%s' % v for v in z['k'])
        if pick and not any(name.startswith(p) for p in pick.split(',')): continue
        if z['k'][7] > amax: continue
        t = time.time()
        try:
            F = fo.Form((8, 6), [dict(shape='rows', rows=r) for r in z['rows']], 1., level=lv, **kw); r, pc, *_ = resist(F, z['q'], z['k'][7], th, dg); e = 100*(np.diag(r)[:3]/np.diag(np.array(z['R']))[:3]-1); print('%-46s %7.3f %7.3f %7.3f  n %d area %.1e sym %.1e sec %.0f' % (name, *e, F.n, pc[1].sum()-F.area+sum(F.solid), abs(r-r.T).max()/abs(r).max(), time.time()-t), flush=True)
        except Exception as x: print(name, 'FAILED', repr(x)[:200], flush=True)
