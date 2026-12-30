"""older coat (own spline grid carried by each body), as frozen, with its rule for the points. Yardstick only. Options: stiff= (what a rigid body gets), n=, top= (points a side), pl="""
import json, time, numpy as np, scipy.sparse as sp, c3lay, bench3
def convert(S):
    B = []; L = {}
    for b in S.bodies:
        if b.shape == 'ball': raise ValueError('this form takes boxes and bent sheets only')
        o = dict(name=b.name, kind='bent' if b.shape == 'bent' else 'box', ratio='rigid' if b.rigid else b.ratio, c=b.c.tolist(), half=b.half.tolist(), Q=b.Q.tolist())
        if b.shape == 'bent': o['Rad'] = b.Rad; o.pop('Q')
        B.append(o)
    for l in S.loads:
        if 'parts' not in l: raise ValueError('this form takes no old flow')
        L[l['name']] = [dict(on=p['on'], box=p.get('box') or [(-S.bodies[S.bounds[p['on']]].half).tolist(), S.bodies[S.bounds[p['on']]].half.tolist()], f0=p['f0'], A=p['A'], c=p['c']) for p in l['parts']]
    return dict(name=S.name, room=S.room.tolist(), al=S.al, bodies=B, loads=L, opens=[])
def solve(S, cell, lift=1., stiff='1e7', n='5', top='7', pl='0', count='1', under='0', **o):
    cell = 2 / round(2 / cell); t0 = time.time(); m = c3lay.Model(convert(S), cell, .5 * cell, 'auto', cell, float(stiff), (1,), float(pl), wall=False, mirror=round(6 / cell) % 2 == 0, under=int(under)); m.byrule = True; n, top = int(n), int(top)
    while True:
        t1 = time.time(); m.build(n, n); m.boxes = None; m.ei = None; m.L = None; t2 = time.time(); cnt = []
        if int(count):
            K = sp.csr_matrix((m.val.copy(), m.idx.astype(np.int64), m.ip.astype(np.int64)), (m.N, m.N)); fam = np.searchsorted(m.fam[:, 0], np.arange(m.N0), side='right') - 1; lab = np.zeros(m.N, int)
            for k, s in m.new: i = np.flatnonzero(k >= 0); lab[k[i]] = m.fb[fam[i]]
            F = m.b.copy()
        m.solve(shift=1e-10 * lift); t3 = time.time(); r = m.reading(n + 1, n + 1); w = [float(np.abs(r['one']).max()), float(np.abs(r['mix']).max())]; ok = w[0] <= 1 and w[1] <= 2.5
        if ok or n >= top: break
        n += 1
    out = dict(P=m.C, n=int(m.N), pts=int(m.npt), n_side=n, t_setup=round(t2 - t1, 1), t_solve=round(t3 - t2, 1), t_all=round(t3 - t0, 1), warn=[] if ok else ['points: %.2g %.2g' % tuple(w)], word=w)
    if int(count):
        parts = [bench3.steps(K[a:b][:, a:b], F[a:b], lab[a:b], 1e-10 * lift) for a, b in zip(m.sp[:-1], m.sp[1:])]; out['count'] = parts; out['steps'] = {k: [0 if any(p[k][i] == 0 for p in parts) else max(p[k][i] for p in parts) for i in range(3)] for k in ('diag', 'split', 'lap')}; out['stored'] = sum(p['stored_matrix'] for p in parts)
    return out
