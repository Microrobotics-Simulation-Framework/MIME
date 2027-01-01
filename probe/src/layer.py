"""layer.py: a soft block in a long still room, or a soft disc in a ring, pushed to and fro by a push per area AMP sin(w t) x place, across (odd: no net flow is asked; in the ring times 2 r^2 - 1).
python layer.py box|disc RHO_SOFT RHO MU G AMP SWING STEP H T OUT.json [w=6]   -> speeds and moves at the middle"""
import sys, json, time, numpy as np
import march, soft, form as fm, step as st, ring
def main(a):
    kind = a[0]; rs, rho, mu, G, amp, Ts, dt, H, T = map(float, a[1:10]); o = dict(z.split('=') for z in a[11:]); w = 2*np.pi/Ts; eps = 2.5e-6*(H/.25)
    if kind == 'box': L = float(o.get('w', 6)); mid = np.array([L/2+1.03, 1.]); body = fm.straight(fm.box(L, 1.), H, rs, G); F = fm.Form([fm.room(L+2, 2., H/2, .6, H, 1., .5), body], mu, rho, eps); ys = np.array([.2, .4, .499999, .6, .8]); at = mid+np.stack([0*ys, ys], 1)
    else: m2 = ring.room(2., H)[1]; mid = m2; body = fm.softdisc(1., H, rs, G); F, _ = ring.form([body], mu, rho, eps, 2., H); ys = np.array([.3, .6, .999999, 1.3, 1.6]); at = mid+np.stack([0*ys, ys], 1)
    m = st.mt.Matter(body); X = m.Y+mid; S = st.Sim.__new__(st.Sim); S.matter = {1: m}; v = np.r_[0., 0, 0, S.grid(1, X).ravel()]; S = st.Sim(F, v, np.array([[False]*3]), int(o.get('passes', 2)), X={1: X}); i = int(np.hypot(*(m.Y-[0, ys[2]]).T).argmin()); odd = np.stack([m.Y[:, 1], 0*m.Y[:, 1] if kind == 'box' else -m.Y[:, 0]], 1)*(1 if kind == 'box' else 2*(m.Y**2).sum(1)-1)[..., None] if kind != 'box' else np.stack([m.Y[:, 1], 0*m.Y[:, 1]], 1); R = dict(args=a, n=F.n, ys=ys.tolist(), t=[], u=[], d=[], W=[], rep=[], halved=[], alarm=[], det=[], own=m.Y[i].tolist())
    def one(t0, t1, deep=0):
        g = amp*(np.cos(w*t0)-np.cos(w*t1))/w/(t1-t0); load = lambda n: n['V'][1].T@(m.M2@(g*odd)).T.ravel()
        try: f, b = S.settle(t1-t0, np.zeros((1, 3)), lambda q: (np.zeros(3), np.zeros(3)), load, None); S.accept(); return b
        except st.Unsettled as e:
            if deep: raise SystemExit('STOP %s' % e)
            print('HALVED', t0, e, flush=True); R['halved'].append(t0); one(t0, (t0+t1)/2, 1); return one((t0+t1)/2, t1, 1)
    for k in range(int(round(T/dt))):
        z = time.time(); b = one(k*dt, (k+1)*dt); u = S.flow(at); [R[q].append(x) for q, x in (('t', (k+1)*dt), ('u', u.tolist()), ('d', (S.X[1][i]-m.Y[i]-mid).tolist()), ('W', b['stored']), ('rep', b['repeats']), ('det', [float(q) for q in b['det']]))]
        if k in (0, int(round(T/dt))-1): R['alarm'].append(float(S.alarm()))
        print('t %.4f u %s d %s rep %d %.0fs' % ((k+1)*dt, u[:, 0].round(5), R['d'][-1], b['repeats'], time.time()-z), flush=True); json.dump(R, open(a[10], 'w'))
main(sys.argv[1:])
