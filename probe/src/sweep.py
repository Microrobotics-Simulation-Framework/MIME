"""sweep.py: one step at many places (SWEEP of the sheet).  python sweep.py disc-x|box-x|box-y|box-t|disc-y POINT cell=.5 dt=.05 places=16 [zoom=1] [grad=1] [read=x,hold]"""
import sys, json, os
from march2 import *
def held(bd, room, pose, a, V, old=None, nq=6):    # force x, y and torque that move the told body at speed V = (x, y, spin) over one step (a = density / step; 0: no inertia); old(points n x 2) -> the flow the matter brings
    m = Mats(bd, room, pose, nq=nq); N, nb = m.N, m.nb; V = np.asarray(V, float); G = np.zeros((N, 2)); G[nb:nb+3] = [[V[0], V[1]], [0, V[2]], [-V[2], 0]]; rh = np.zeros((N, 2))
    if old is not None:
        for t in m.t:
            v = old(np.stack([t.P.x.ravel(), t.P.y.ravel()], 1)).reshape(t.P.x.shape+(2,)); np.add.at(rh, t.id, np.matmul(np.swapaxes(t.V*t.w[..., None], 1, 2), v))
    A = a*m.mass()+m.visc(); B = m.div()[m.ponn]; f = np.r_[m.free, m.free]; S = Saddle(A[f][:, f], B[:, f], m.Q[m.ponn][:, m.ponn]); gv, rh = G.T.ravel(), a*rh.T.ravel(); z, p = S((rh-A@gv)[f], -(B@gv)); X = gv.copy(); X[f] += z; F = m.rig.T@(A@X-rh+B.T@p); held.counts = dict(unknowns=int(f.sum()+m.ponn.sum()), pieces=m.npc, points=m.npts, rounds=S.rounds, per_point=39); S.close(); return F
if __name__ == '__main__':
    import scene9, rec
    way, point = sys.argv[1:3]; o = dict(z.split('=') for z in sys.argv[3:]); cell, dt, n = float(o.pop('cell', .5)), float(o.pop('dt', .05)), int(o.pop('places', 16)); zo, gr = o.pop('zoom', '0') == '1', o.pop('grad', '0') == '1'; names = o.pop('read', 'x,hold' if point != 'REST' else 'x,y,turn').split(','); nq = int(o.pop('nq', 6)); bd, room = form(way, cell, **o); test = 'sweep-'+way; os.makedirs('out', exist_ok=True)
    for name in names:
        hold = name == 'hold'
        def f(q):
            S = scene9.one(test, q, point, dt, old=hold); b = S.bodies[0].pose; V = S.d['hold']['V'] if hold else dict(x=[1, 0, 0], y=[0, 1, 0], turn=[0, 0, 1])[name]; F = held(bd, room, (*b.c, b.th), scene9.POINT[point]/dt, V, S.old if hold else None, nq); return F[2:] if name == 'turn' else F[:2]
        R = rec.Rec('VE2', test+':'+name, point, cell=cell, dt=dt)
        for q in np.arange(n)/n: R.add(q, f(q), **held.counts)
        if zo: R.zoom(f)
        if gr: [R.gradient(f, q) for q in (.37,)]
        try: tr = scene9.truth(test, point, name)
        except Exception as e: tr = None; print('no truth', e)
        row = R.row(tr); rec.append(row, 'out/rows.jsonl'); print(rec.table([row]).split('\n')[-1], flush=True); print('  F', np.array(R.F)[:3].round(4).tolist(), 'ref', np.asarray(tr[1])[:2].round(4).tolist() if tr else None, 'zoom', R.z and {k: v for k, v in R.z.items() if k != 'hist'}, 'slopes', R.g and [R.g['apart_pct'], R.g['one_slope']], flush=True)
