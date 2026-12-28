"""python scf.py OUT.json case=NAME(scn.py)|disc dt=.05 share=.25 h=1 : the frozen soft march on fresh scenes. march, laws, carry are used unchanged; readings as in soft4.py"""
import sys, json, math, time, numpy as np, march as M, laws as W, scn
from runs import rect
from soft4 import Own
def disc(a):
    """a soft disc of equal area to radius .5, heavier than the fluid, falling in a closed room 4 x 8"""
    n = int(a['n']); r = .5*math.sqrt(2*math.pi/(n*math.sin(2*math.pi/n))); t = 2*math.pi*(np.arange(n)+.5)/n
    return dict(room=(4., 8.), c=(2., 4.4), G=float(a['G']), rho=.1, rhos=.3, mu=1., T=float(a['T'] or 1.), f=lambda X, t: np.tile([0., -5.], (len(X), 1))), np.array([2., 4.4])+r*np.stack([np.cos(t), np.sin(t)], 1)
def main(out, kw):
    a = dict(case='soft', dt='.05', share='.25', h='1', ns='.2', its='8', tol='3e-4', T='', G='50', n='24', law=''); a.update(kw); dt = float(a['dt'])
    if a['case'] == 'disc': z, P = disc(a)
    else: z = scn.fell(a['case']); P = rect(*z['h'], float(a['ns']), np.array(z['c']), 0.)
    c = np.array(z['c']); T = float(a['T'] or z['T']); A0 = M.lb.area(P); hx, hy = z.get('h', (.5, .5)); k = [int(np.argmin(np.hypot(*(P-c-[sx*hx, sy*hy]).T))) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; X, Y = z['room']
    L = [W.Speed(z['rhos']), W.Spring(z['G'], 1.), Own(c, z['f'])]
    if a['law']: import mine; L = mine.stuff(a['law'], z, c, Own)
    w = M.World([[0, 0], [X, 0], [X, Y], [0, Y]], [W.Speed(z['rho']), W.Rub(z['mu'])], [dict(poly=P, laws=L)], float(a['h'])); w.begin(lambda X: 0*X, dt); rows = []; sums = dict(lost=0., work=0., num=0.); t0 = time.time()
    for i in range(int(round(T/dt))):
        r = w.step(dt, float(a['share']), its=int(a['its']), tol=float(a['tol'])); o = w.own[1]; V = o['V']; A = V.sum(); v = o['v']; F = np.einsum('n,nij->ij', V, v['F'])/A; ks = .5*z['rhos']*float(V@(v['speed']**2).sum(1)); sums['lost'] += r['rub']; sums['work'] += r['work']; sums['num'] += r['lost']+r['springloss']
        q = dict(t=w.t, cx=V@o['X'][:, 0]/A, cy=V@o['X'][:, 1]/A, vx=V@v['speed'][:, 0]/A, vy=V@v['speed'][:, 1]/A, Fxx=F[0, 0], Fxy=F[0, 1], Fyx=F[1, 0], Fyy=F[1, 1], K_solid=ks, K_fluid=r['kin']-ks, E_stretch=r['spring'], **sums, area=M.lb.area(w.out[0])/A0-1, bal=r['bal'] or 0., false=r['false'], one=r['one'], it=r['it'], ch=r['ch'], n=r['n'], sec=time.time()-t0, area0=A0, low=w.out[0][:, 1].min()); q.update({s+x: w.out[0][j][d] for s, j in zip(('p00', 'p10', 'p11', 'p01'), k) for d, x in enumerate('xy')}); q.update({n: float(V@v[n])/A for n in v if v[n].ndim == 1}); q = {s: float(b) for s, b in q.items()}; rows.append(q); json.dump(dict(args=a, rows=rows), open(out, 'w'))
        print(' '.join('%s %.4g' % (s, q[s]) for s in ('t', 'cx', 'cy', 'vx', 'vy', 'Fxx', 'Fxy', 'K_solid', 'K_fluid', 'E_stretch', 'lost', 'work', 'num', 'area', 'bal', 'false', 'one', 'it', 'ch', 'n', 'sec')), flush=True)
if __name__ == '__main__': main(sys.argv[1], dict(q.split('=', 1) for q in sys.argv[2:]))
