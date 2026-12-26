"a bent strip (1/20, clamped) let go from rest, one long step of .4 to 2.4 of its slowest wave: difference of one step and two halves in places and in h/2 x rates, and the true error. python hit.py OUT bend"
import sys, json; from hv import *
np.seterr(all='ignore'); out = []; a = float(sys.argv[2])
for f in np.linspace(*[float(z) for z in sys.argv[3:5]], int(sys.argv[5])):
    S = build('H0')[0]; w1 = 3.516*np.sqrt(EY*.05**2/12); h = f*2*np.pi/w1; X = S.X; r = R2(S, h, 0*X); r.pd = True
    r.x = np.stack([(1/a - X[:, 1])*np.sin(a*X[:, 0]), 1/a - (1/a - X[:, 1])*np.cos(a*X[:, 0])], 1).ravel(); r.x[S.fix] = X.ravel()[S.fix]; W = dict.fromkeys(('pass', 'tries', 'uns', 'most', 'neg', 'fac', 'lost', 'stall'), 0)
    w = one(r, h, 60, False, W); u = one(r, h/2, 60, False, W); v = one(u, h/2, 60, False, W) if u else None
    if not (w and v): out.append((float(f), None)); print('%.3f not settled' % f); continue
    y, own, n = truth(r, h, 1e-3, v.x); d = far(w.x, v.x), h/2*far(w.v, v.v), far(v.x, y) if y is not None else None, w.pd and u.pd and v.pd, ripple(w, u, v.v - w.v) if w.pd else None; out.append((float(f), *d)); print('%.3f places %.4f rates %.4f error %s positive %s ripple %s' % (f, d[0], d[1], d[2] and round(d[2], 5), d[3], d[4]), flush=True)
    json.dump(out, open(sys.argv[1], 'w'))
