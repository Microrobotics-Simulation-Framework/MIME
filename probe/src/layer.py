"""layer.py: a soft block in a long still room, pushed to and fro by a push per area AMP sin(w t) x place, across (odd: no net flow is asked).
python layer.py box RHO_SOFT RHO MU G AMP SWING STEP H T OUT.json [w=6]   -> speeds and moves at the middle"""
import sys, json, time, numpy as np
import form as fo, soft as so, step as st
def main(a):
    rs, rho, mu, G, amp, Ts, dt, H, T = map(float, a[1:10]); o = dict(z.split('=') for z in a[11:]); w = 2*np.pi/Ts; L = float(o.get('w', 6)); mid = np.array([L/2+1.03, 1.]); ys = np.array([.2, .4, .499999, .6, .8]); at = (mid+np.stack([0*ys, ys], 1)).tolist()
    F = fo.Form((L+2, 2.), [dict(box=[L, 1.], G=G, rho=rs)], rho, mu, level=H/.25)
    def push(t, m, X):
        f = np.zeros((m.N, 2)); V = m.rest[m.T]; A = abs((V[:, 1, 0]-V[:, 0, 0])*(V[:, 2, 1]-V[:, 0, 1])-(V[:, 1, 1]-V[:, 0, 1])*(V[:, 2, 0]-V[:, 0, 0]))/2
        for k in (3, 4, 5): np.add.at(f[:, 0], m.T[:, k], A/3*amp*np.sin(w*t)*m.rest[m.T[:, k], 1])
        return f.ravel()
    s = so.Soft(F, mid, G, np.eye(2), [None]*3, [None]*3, push, 0., int(o.get('passes', 2)), print, at); i = int(np.hypot(*(s.m.rest-[0, .5]).T).argmin()); R = dict(args=a, n=F.n, ys=ys.tolist(), t=[], u=[], d=[], rep=[], halved=[], alarm=[], det=[], own=s.m.rest[i].tolist(), end='done')
    try:
        for k in range(int(round(T/dt))):
            z = time.time()
            try: h = s.advance(dt)
            except st.NotSettled as e: print('HALVED', s.t, e); R['halved'].append(s.t); s.advance(dt/2); h = s.advance(dt/2)
            u = np.array(h['flow']); [R[q].append(x) for q, x in (('t', (k+1)*dt), ('u', u.tolist()), ('d', (s.m.X[i]-s.m.rest[i]-mid).tolist()), ('rep', h['repeats']), ('alarm', float(h['alarm'])), ('det', h['det']))]; print('t %.4f u %s d %s rep %d %.0fs' % ((k+1)*dt, u[:, 0].round(5), R['d'][-1], h['repeats'], time.time()-z), flush=True); json.dump(R, open(a[10], 'w'))
    except st.Stop as e: R['end'] = 'STOP '+str(e); print(R['end'])
    json.dump(R, open(a[10], 'w'))
main(sys.argv[1:])
