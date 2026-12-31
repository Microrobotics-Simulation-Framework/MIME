"""jref.py: fitted references for a drawn march. python jref.py rm NAME OUT dt=.00625 f=1 order=2 [hard=1] (mesh rebuilt as it goes); python jref.py al NAME OUT dt=.0125 (mesh that stretches; another program). Rows: t, F of the body on the water x, y, torque, energy, work, rubbed, ..."""
import sys, time, numpy as np, jscn
def rm_(d, o):
    import rmrun; m = jscn.march(d); a, b = m['room']; room = np.array([[0, 0], [a, 0], [a, b], [0, b]], float); P = m['bodies'][0]['rest']
    if 'R' in d: n = len(P); P = P*(np.pi/(n/2*np.sin(2*np.pi/n)))**.5           # polygon of the circle's area
    S = dict(room=room, shapes=[P], q0=[m['pose'](0.)], rho=m['rho'], mu=1., T=m['T'], told=lambda t: [m['rate'](t)], pose=lambda t: [m['pose'](t)]); dt = float(o.get('dt', .00625)); f = float(o.get('f', 1)); w = float(o.get('w', .012))*f; M = rmrun.March(S, dt, order=int(o.get('order', 2)), every=max(1, round(.1/dt)), geo=dict(lay=w, laywall=2*w, hc=w/20, hmax=.5*f)); L = []
    for i in range(round(m['T']/dt)):
        z = M.step(); ho = z['ho']; L.append([z['t'], *(-np.array(z['F'])), z['E'], z['work'], z['diss'], z['E']-z['dE'], z['n'], ho['dE'] if ho else 0.])
    return np.array(L)
def al_(d, o):
    import ale9, scene9; m = jscn.march(d); m['name'] = 'x'; scene9.march = lambda *a: m; hi = np.array(m['room'])
    class F(ale9.Flow):
        def fade(s, x, i): c = s.qm[i]; return np.interp(x, [0, c-1.5, c+1.5, hi[i]], [0, 1, 1, 0])
        def rim(s): return min(*s.qm[:2], *(hi-s.qm[:2]))-.02
        def share(s, r): return np.clip((s.rim()-r)/(s.rim()-1.42), 0, 1)
        def vert(s, q):
            p = s.p0.copy()
            if s.turn: y = p-s.qm[:2]; a = (q[2]-s.qm[2])*s.share(np.hypot(*y.T)); c, z = np.cos(a), np.sin(a); p = s.qm[:2]+np.stack([c*y[:, 0]-z*y[:, 1], z*y[:, 0]+c*y[:, 1]], 1)
            else: p = p+np.stack([(q[i]-s.qm[i])*s.fade(p[:, i], i) for i in (0, 1)], 1)
            return np.r_[p, p[s.e].mean(1)]
        def wind(s, q, z):
            p = s.p0
            if s.turn: a = z[2]*s.share(np.hypot(*(p-s.qm[:2]).T)); Y = s.vert(q)[:s.nc]-s.qm[:2]; w = a[:, None]*np.stack([-Y[:, 1], Y[:, 0]], 1)
            else: w = np.stack([z[i]*s.fade(p[:, i], i) for i in (0, 1)], 1)
            return np.r_[w, w[s.e].mean(1)]
    A = F('spin-x' if d['V'][0] == d['V'][1] == 0 else 'glide-x', 'x', float(o.get('dt', .0125)), float(o.get('f', 1)), .3, int(o.get('order', 2))); return A.run(m['T'])
if __name__ == '__main__':
    k, n, out = sys.argv[1:4]; o = dict(v.split('=') for v in sys.argv[4:]); d = jscn.load(n, int(o.get('hard', 0))); d['T'] = float(o.get('T', d['T'])); t = time.time(); L = dict(rm=rm_, al=al_)[k](d, o); np.savez(out, L=L); i = [int(np.argmin(abs(L[:, 0]-v))) for v in (.5, .75, 1.)]; print(k, n, o, 'rows t F', np.round(L[i, :4], 4).tolist(), round(time.time()-t), 's', flush=True)
