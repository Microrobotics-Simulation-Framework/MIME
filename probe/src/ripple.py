"""ripple.py OUT.json POINT STEP [body=box|disc steps=2 places=41 span=.02 gap=.056 plant=0 + the program's keys]: the same start from rest at places shifted along the floor; what a cubic leaves of the force at the last step"""
import sys, json, numpy as np, form as fo, step as st, run as rn, lay as ly
a = sys.argv[1:]; o = dict(z.split('=') for z in a[3:]); pt, dt = a[1], float(a[2]); kw = {k: rn.KEYS[k](o[k]) for k in rn.KEYS if k in o}; rho = dict(FLAGSHIP=100., HARD=1000.)[pt]
if 'law' in kw or 'wall' in kw: kw.setdefault('lay', dt)
kw.setdefault('n', ly.LAW['n'] if kw.get('law') else 64 if pt == 'HARD' else 32); b = dict(box=[1., 1.]) if o.get('body', 'box') == 'box' else dict(R=.5); F = fo.Form([8, 6], [b], rho, level=float(o.get('level', 1)), **kw); V = np.array([[float(z) for z in o.get('V', '1,0,.4').split(',')]]); N = int(o.get('places', 41)); x = np.linspace(0, float(o.get('span', .02)), N); Y = []; y0 = .5+float(o.get('gap', .056))
for e in x:
    K = int(o.get('steps', 2)); q1 = np.array([[3.61+e, y0, 0.]]); q0 = q1-K*dt*V*np.array([0, 1, 1]); m = st.March(F, q0, lambda t: q0+t*V, lambda t: V, alarm=False)          # the gap and the angle asked for hold at the END of the last step
    for k in range(K): h = m.advance(dt)
    Y.append(h['force']); json.dump(dict(options=o, point=pt, step=dt, n=F.n, x=x.tolist(), Y=np.array(Y).tolist()), open(a[0], 'w'))
Y = np.array(Y)+float(o.get('plant', 0))*np.abs(Y[0]).max()*np.sin(2*np.pi*x/.01)[:, None]*np.array([1, 0, 0]); t = 2*x/x[-1]-1; off = Y-np.polynomial.chebyshev.chebval(t, np.polynomial.chebyshev.chebfit(t, Y, 3)).T; s = np.hypot(Y[:, 0], Y[:, 1]).max()
print(pt, dt, a[3:], 'n', F.n, 'force', Y[0].round(2), 'ripple rms %', (100*np.sqrt((off**2).mean(0))/s).round(4), 'worst %', (100*abs(off).max(0)/s).round(4), 'absolute worst', abs(off).max(0).round(4), flush=True)
