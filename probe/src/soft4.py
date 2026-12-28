"""python soft4.py OUT.json case=blocksoft|blockstiff|barsoft|barstiff dt=.05 share=.25 h=1 : a soft body in dense fluid, loads that stay with the matter, stretch stored"""
import sys, json, math, numpy as np, march as M, laws as W
from runs import rect
CASE = dict(blocksoft=((2.6, 2.1), 1.4, .9, 300.), blockstiff=((2.6, 2.1), 1.4, .9, 3000.), barsoft=((3.1, 1.9), 2.4, .3, 3000.), barstiff=((3.1, 1.9), 2.4, .3, 30000.))
class Own:
    """a push that belongs to the matter: birthplace is one more number per mass"""
    stores = dict(born='mass')
    def __init__(s, c, fun): s.c, s.fun = np.array(c), fun
    def start(s, X, u): return dict(born=X-s.c)
    def give(s, v, T, G, g, end): return dict(f=lambda X, t: s.fun(v['born'], t))
def load(case):
    g = lambda t: math.sin(math.pi*t/.6)**2 if t < .6 else 0.
    if case[:2] == 'bl': return lambda B, t: g(t)*np.stack([220+330*B[:, 1], 40+60*B[:, 0]], 1)
    return lambda B, t: g(t)*np.stack([0*B[:, 0], 30-600*np.cos(np.pi*B[:, 0]/1.2)], 1)
def main(out, kw):
    a = dict(case='blocksoft', dt='.1', share='B.05,M.45,M.45,B.05', h='1', ns='.2', its='8', tol='3e-4', T='1.5', rho='100'); a.update(kw); f = {k: float(v) for k, v in a.items() if k not in ('case', 'share')}; c, lx, ly, m = CASE[a['case']]; P = rect(lx/2, ly/2, f['ns'], np.array(c), 0.); rho = f['rho']; k = [int(np.argmin(np.hypot(*(P-np.array(c)-[sx*lx/2, sy*ly/2]).T))) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    w = M.World([[0, 0], [6, 0], [6, 4], [0, 4]], [W.Speed(rho), W.Rub(1.)], [dict(poly=P, laws=[W.Speed(rho), W.Spring(m, 1.), Own(c, load(a['case']))])], f['h']); w.begin(lambda X: 0*X, f['dt']); rows = []; sums = dict(lost=0., work=0., num=0.)
    for i in range(int(round(f['T']/f['dt']))):
        r = w.step(f['dt'], a['share'], its=int(f['its']), tol=f['tol']); o = w.own[1]; V = o['V']; A = V.sum(); v = o['v']; F = np.einsum('n,nij->ij', V, v['F'])/A; ks = .5*rho*float(V@(v['speed']**2).sum(1)); sums['lost'] += r['rub']; sums['work'] += r['work']; sums['num'] += r['lost']+r['springloss']
        q = dict(t=w.t, cx=V@o['X'][:, 0]/A, cy=V@o['X'][:, 1]/A, vx=V@v['speed'][:, 0]/A, vy=V@v['speed'][:, 1]/A, Fxx=F[0, 0], Fxy=F[0, 1], Fyx=F[1, 0], Fyy=F[1, 1], K_solid=ks, K_fluid=r['kin']-ks, E_stretch=r['spring'], **sums, area=M.lb.area(w.out[0])/(lx*ly)-1, bal=r['bal'] or 0., false=r['false'], one=r['one'], it=r['it'], ch=r['ch'], n=r['n'], sec=r['sec']); q.update({s+x: w.out[0][j][d] for s, j in zip(('p00', 'p10', 'p11', 'p01'), k) for d, x in enumerate('xy')}); q = {s: float(z) for s, z in q.items()}; rows.append(q); json.dump(dict(args=a, rows=rows), open(out, 'w'))
        print(' '.join('%s %.4g' % (s, q[s]) for s in ('t', 'cx', 'cy', 'vx', 'vy', 'Fxx', 'Fxy', 'K_solid', 'K_fluid', 'E_stretch', 'lost', 'work', 'num', 'area', 'bal', 'false', 'one', 'it', 'ch', 'n', 'sec')), flush=True)
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=', 1) for z in sys.argv[2:]))
