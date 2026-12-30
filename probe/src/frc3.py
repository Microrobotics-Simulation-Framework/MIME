"""second coat (the water reads the body's place as an average), as scored, with points laid without a fitted mesh. Yardstick only. One box or bent sheet. Options: stiff=, n=, drop="""
import time, numpy as np, scipy.sparse as sp, geo, rclay, bench3, fc3d
def convert(S):
    o = fc3d.convert(S); b = o['bodies'][0]
    if len(S.bodies) > 1: raise ValueError('this form takes one body only')
    R = b.get('Rad', 0.); b['arcs'] = [[1 / R if R else 0., 2 * b['half'][0]]]; b['beta'] = 0.; b['kind'] = 'bent'; g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 9)] * 3, indexing='ij'), -1).reshape(-1, 3) * b['half']; x = S.bodies[0].fwd(g); wall = float(min(x.min(), (S.room - x).min()))
    if not R: b.pop('Rad', None)
    Q = np.array(b.get('Q', np.eye(3))); o['mirror'] = bool(abs(b['c'][1] * 2 - S.room[1]) < 1e-12 and abs(Q[1, 1] - 1) < 1e-14); o['gaps'] = dict(wall=wall, self=9.); return o
def solve(S, cell, lift=1., stiff='1e7', n='5', drop='1e-4', count='1', word='1', **o):
    t0 = time.time(); n = int(n); D = convert(S); b = D['bodies'][0]; b['ratio'] = float(stiff) if b['ratio'] == 'rigid' else b['ratio']; f = geo.Form(D, h=cell, hb=.5 * cell, w=cell); P, rep = rclay.points(D, f.sh, n, 1., cell, knots=f.g); Q, _ = rclay.points(D, f.sh, 4, .8, cell, knots=f.g); f.touch(Q); f.assemble(P); t1 = time.time(); f.keep = int(count); f.solve(drop=float(drop), shift=1e-12 * lift); t2 = time.time()
    out = dict(P=f.C, n=int(sum(np.atleast_1d(f.N))), pts=int(f.np), n_side=n, t_setup=round(t1 - t0, 1), t_solve=round(t2 - t1, 1), warn=[])
    if int(count):
        parts = [bench3.steps(sp.csr_matrix(A), F, l, 1e-10 * lift) for A, F, l in f.eq]; out['count'] = parts; out['steps'] = {k: [0 if any(p[k][i] == 0 for p in parts) else max(p[k][i] for p in parts) for i in range(3)] for k in ('diag', 'split', 'lap')}; out['stored'] = sum(p['stored_matrix'] for p in parts)
    if int(word): f.K = None; R, _ = rclay.points(D, f.sh, n + 1, 1.25, cell, D=.8 * rep['D'], shift=.37, knots=f.g); r = f.reading(R); out['word'] = [float(np.abs(r['one']).max()), float(np.abs(r['mix']).max())]; out['warn'] = [] if out['word'][0] <= 1 else ['points: %.2g %.2g' % tuple(out['word'])]
    return out
