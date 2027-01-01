"""slide.py SCENES.json NAME POINT STEP OUT.json [n=33 by=.000625 k=4 kick=0 level= ...]: the same start from rest at n places `by` apart along the way; the force of step k at each. Ripple = what a curve of degree 4 leaves. kick: a planted wobble, % of the force, wavelength .008"""
import sys, os, json, time, numpy as np; D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import scene10 as sc, form as fo, step as st, run as rn
f, name, pt, dt, out = sys.argv[1:6]; o = dict(z.split('=') for z in sys.argv[6:]); dt = float(dt); d = sc.load(name, f); rho = dict(d['rho'], REST=0.)[pt]; fkw = {k: rn.KEYS[k](o[k]) for k in rn.KEYS if k in o}; n = int(o.get('n_places', 33)); by = float(o.get('by', .000625)); K = int(o.get('k', 4)); kick = float(o.get('kick', 0))
if pt == 'HARD' and 'law' not in o: fkw.setdefault('n', 64)
F = fo.Form(d['room'], d['bodies'], rho, d['mu'], level=float(o.get('level', 1)), **fkw); V = np.array(d['move']['V'], float); u = V/np.hypot(*V[:, :2].T).max(); Y = []; x = (np.arange(n)-(n-1)/2)*by; P = sc.pose(d)
for s in x:
    w = time.time(); q0 = np.array(d['q0'])+s*(np.array([[1., 0, 0]]) if o.get('const') else u); m = st.March(F, q0, (lambda t, q0=q0: q0+V*t), (lambda t: V), alarm=False) if o.get('const') else st.March(F, q0, lambda t, s=s: P(t)+s*u, sc.rate(d), alarm=False); h = None
    for i in range(K): h = m.advance(dt)
    Y.append(h['force']); print('%.5f' % s, h['force'].round(3), '%.0f s' % (time.time()-w), flush=True)
Y = np.array(Y).reshape(n, -1); nb = Y.shape[1]//3; size = np.array([v for b in range(nb) for v in ([np.hypot(Y[:, 3*b], Y[:, 3*b+1]).max()]*2+[max(abs(Y[:, 3*b+2]).max(), .1*np.hypot(Y[:, 3*b], Y[:, 3*b+1]).max())])]); Z = 100*Y/size; c = np.polynomial.chebyshev; t = 2*x/(x[-1]-x[0])
def left(Z): return Z-c.chebval(t, c.chebfit(t, Z, 4)).T
R = left(Z); Q = left(Z+.1*np.sin(2*np.pi*x/(.013*by/.001))[:, None])-R
r = dict(scene=name, point=pt, step=dt, options=o, n=F.n, x=x.tolist(), Y=Y.tolist(), size=size.tolist(), worst=abs(R).max(0).tolist(), rms=np.sqrt((R**2).mean(0)).tolist(), planted_read=float(abs(Q).max())); json.dump(r, open(out, 'w')); print('RIPPLE', name, pt, dt, o, 'n', F.n, 'worst %', np.round(r['worst'], 4), 'rms', np.round(r['rms'], 4), 'planted .1 reads %.3f' % r['planted_read'])
