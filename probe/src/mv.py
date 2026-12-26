"""marching checks (test 6 b and a free body): python mv.py CASE H STEPS_A_CELL STEPS"""
import sys, json, time, numpy as np, iface, vform, scenes
from iface import *
def case(n, rho=100.):
    W = scenes.ROOM; v = lambda *a: dict(v=list(a), a=[0., 0., 0.], om=0., ph=0.)
    if n == 'corner': return scene(n, 't', W, [box((4.3, 3.1), 2.4, 1.6, .3)], [v(1., .6, 0.)], rho)
    if n == 'side': return scene(n, 't', W, [box((4.3, 3.1), 2.4, 1.6)], [v(1., 0., 0.)], rho)
    if n == 'gap': return scene(n, 't', W, [box((4.3, .8+.5), 2.4, 1.6)], [v(0., -1., 0.)], rho)
    if n == 'free': return scene(n, 't', W, [box((4.3, 3.1), 2.4, 1.6, .3)], [dict(free=dict(mass=2*rho*3.84, inertia=2*rho*3.84*(2.4**2+1.6**2)/12, load=[0., -400., 0.]))], rho)
    if n == 'still': return scene(n, 't', W, [box((4.3, 3.1), 2.4, 1.6, .3)], [v(0., 0., 0.)], rho)
if __name__ == '__main__':
    n, h, N, S = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); sc = case(n); dt = 1/N; t = time.time(); r = vform.path(sc, h, scenes.OFF, dt, S, steady=n not in ('free',)); b = r['K']-r['Kw']+r['Kd']+dt*r['D']-dt*r['P']; m = np.maximum.reduce([r['K'], r['Kw'], dt*abs(r['D']), abs(dt*r['P'])]); jump = np.r_[0, r['Kw'][1:]-r['K'][:-1]]
    print(n, 'h', h, 'steps a cell', N, 'balance, share of largest term: worst %.1e' % abs(b/np.maximum(m, 1e-300)).max(), 'residual %.1e' % r['res'].max(), 'energy read again, share: %.1e' % abs(jump/np.maximum(r['K'], 1e-300)).max(), 'sec', round(time.time()-t))
    for i in range(0, S, max(S//12, 1)): print('t %.3f' % r['t'][i], 'pose', np.round(r['pose'][i, 0], 4), 'q', np.round(r['q'][i, 0], 4), 'F', np.round(r['F'][i, 0], 2), 'K %.3f D %.3f' % (r['K'][i], r['D'][i]), flush=True)
