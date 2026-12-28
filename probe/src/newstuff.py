"""Two stuffs nobody has declared before; march.py, field.py, laws.py, carry.py untouched. python newstuff.py OUT case=... n=2
brine: a fluid whose dissolved salt makes it heavy and thick. gel: a soft body with fibres that move with it, bear only pull, and are weakened by a dissolved drug"""
import sys, json, time, numpy as np, laws as W, path, march as M
from runs import rect
a = dict(case='gel', n='2', dt='.05', its='6', k='800')
#--- declaration 1
class Brine:
    stores = {}
    def __init__(s, mu, thick, heavy): s.mu, s.th, s.he = mu, thick, heavy
    def start(s, X, u): return {}
    def give(s, v, T, G, g, end): c = v['salt']; return dict(eta=s.mu*np.exp(s.th*c), f=lambda X, t: np.stack([0*c, -s.he*c], 1))
#--- declaration 2
class Fibre:
    stores = dict(d='stretch')
    def __init__(s, k, way, weak=0.): s.k, s.d0, s.weak = k, way, weak
    def start(s, X, u): return dict(d=np.repeat(np.array(s.d0, float).reshape(1, 2, 1), len(X), 0))
    def strong(s, v): return s.k*np.exp(-s.weak*v['drug']) if s.weak else s.k
    def give(s, v, T, G, g, end): d = np.linalg.solve(np.eye(2)-T/2*G, v['d'])[:, :, 0]; z = s.strong(v)/2*np.maximum((d**2).sum(1)-1, 0); return dict(sig=np.stack([z*(d[:, 0]**2-d[:, 1]**2), z*d[:, 0]*d[:, 1]], 1))
    def energy(s, v): return s.strong(v)/8*np.maximum((v['d'][:, :, 0]**2).sum(1)-1, 0)**2
#--- end
def main(out):
    n, dt, c = int(a['n']), float(a['dt']), (2.6, 2.1); P = rect(.7, .45, .2, np.array(c), 0.); s = a['case']; k = float(a['k']); push = W.Push(lambda X, t: np.stack([2500*(X[:, 0]-c[0]), 60+0*X[:, 0]], 1)); salt = W.Heat(.01, lambda X: np.exp(-((X-[2.0, 2.8])**2).sum(1)/.3), 'salt'); drug = W.Heat(.01, lambda X: 1.*(X[:, 0] > c[0]), 'drug'); base = [W.Speed(100.), W.Spring(300., 1.)]; way = (np.cos(.3), np.sin(.3))
    body = dict(gel=lambda: base+[Fibre(k, way), push], none=lambda: base+[Fibre(0., way), push], plain=lambda: base+[push], drug=lambda: base+[Fibre(k, way, 1.), drug, push]).get(s, lambda: base+[push])(); fl = [W.Speed(100.), W.Rub(1.)] if s[:5] != 'brine' else [W.Speed(100.), salt, Brine(1., 0., 0.) if s == 'brine0' else Brine(1., 1.5, 200.)]
    w = M.World([[0, 0], [6, 0], [6, 4], [0, 4]], fl, [dict(poly=P, laws=body)]); rows = []; w.begin(lambda X: 0*X, dt)
    for i in range(n): r = w.step(dt, .25, its=int(a['its']), tol=3e-4); q = dict(t=w.t, vel=w.motion(0), out=w.out[0].tolist(), it=r['it'], ch=r['ch'], **{k_: r[k_] for k_ in ('spring', 'kin', 'work', 'rub', 'lost', 'springloss', 'dspring', 'bal', 'false', 'booked')}, soft=[{k_: [o['total']/o['start']-1, float(o['v'].min()), float(o['v'].max())] for k_, o in f.items()} for f in w.fun], sec=r['sec']); rows.append(q); print(q, flush=True); json.dump(dict(args=a, rows=rows), open(out, 'w'))
if __name__ == '__main__': a.update(z.split('=') for z in sys.argv[2:]); main(sys.argv[1])
