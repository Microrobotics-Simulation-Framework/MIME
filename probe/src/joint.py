"""Two stiff parts on a soft joint, one body frame. python joint.py OUT key=value ... , ... : ratio, dt, h, H, rho (fluid's density), mu, code (form | ref), g (bending pull), Om, T, hf, amax, a, b, w"""
import sys, json, time, numpy as np, one2b, solg, shapes as sh, ref, one2
D = dict(code='form', ratio=100., dt=.04, h=.5, H=.25, rho=1., mu=.1, g=.25, Om=.5, T=1.6, hf=.15, amax=.2, a=2., b=.8, w=.4, G=1., rhob=2., budget=3000.); box = [12., 12.]; c = np.array([6.03, 5.97]); th = .4
def angle(X0, X): x, y = X0 - X0.mean(0), X - X.mean(0); return float(np.arctan2((x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).sum(), (x * y).sum()))
def pull(p, X): z = sh.turn(X, -th)[:, 0]; m = p['a'] / 2; return p['g'] * (abs(z) - m)[:, None] * np.array([-np.sin(th), np.cos(th)])          # keeps the centre
def main(p):
    t0 = time.time(); st = sh.field([(c, 0., 0., p['Om'], p['a'] + .4, 2.5)]); kw = dict(a=p['a'], b=p['b'], w=p['w']); lam = 1.5; out = []; ts = []; E = []; stop = 'end'; stiff = lambda x: np.where(abs(x) > p['w'], p['ratio'], 1.); jt = []
    if p['code'] == 'form':
        P = sh.outline('strip', p['H'], **kw); X, T, b = sh.body_mesh(P, p['H'], sh.cuts(P, p['H'], p['w'], p['b'])); G = p['G'] * stiff(X[T].mean(1)[:, 0]); X = sh.turn(X, th); one2.So.Solid = one2b.So.Solid = solg.Solid
        r = one2b.Run.__new__(one2b.Run); old = solg.Solid.__init__
        def init(s, *a, **k): old(s, *a, **k); s.grade(G, lam * G)
        solg.Solid.__init__ = init; r.__init__(X, T, b, c, box, p['h'], p['dt'], p['rho'], p['mu'], p['rhob'], 1., 1., 1., st); solg.Solid.__init__ = old
        X0 = r.S.X; z = sh.turn(X0, -th)[:, 0]; L, R = np.unique(T[G > p['G'] * 1.5 * (p['ratio'] > 1)][:, 0]), None; q = X[T].mean(1) @ np.array([np.cos(th), np.sin(th)]); L, R = np.unique(T[q < -p['w']]), np.unique(T[q > p['w']]); acc = pull(p, X0).ravel(); E0 = r.E0; led = []
        for i in range(int(round(p['T'] / p['dt']))):
            r.v = r.v + p['dt'] * acc
            try: l = r.step()
            except Exception as e: stop = repr(e)[:90]; break
            x = r.x(); aL, aR = angle(X0[L], x[L]), angle(X0[R], x[R]); ts.append(r.t); out.append([aR - aL, .5 * (aR + aL), l['it'], l['res']]); E.append(l['gap'] / E0)
            if time.time() - t0 > p['budget']: stop = 'budget'; break
    else:
        X, TF, parts, wall = ref.mesh([(('strip', kw), c, th)], box, p['hf'], p['amax'], [True]); TS, face, _ = parts[0]; q = (X[TS[:, :3]].mean(1) - c) @ np.array([np.cos(th), np.sin(th)]); G = p['G'] * stiff(q); acc = np.zeros_like(X); k = np.unique(TS); acc[k] = pull(p, X[k] - c)
        B = dict(c=c, Om=0., rho=p['rhob'], face=face, TS=TS, rig=np.zeros(0, int), G=G, lam=lam * G, mass=0., inertia=0.); s = ref.Ref(X, TF, [B], wall, p['rho'], p['mu'], st, [acc]); L, R = np.unique(TS[q < -p['w']]), np.unique(TS[q > p['w']]); X0 = X.copy()
        dt = p['dt']; tt = [dt / 8 * k for k in range(1, 9)] + [dt * k for k in range(2, int(round(p['T'] / dt)) + 1)]; t1 = 0.
        for t in tt:
            try: s.step(t - t1)
            except RuntimeError as e: stop = repr(e)[:90]; break
            t1 = t; aL, aR = angle(X0[L], s.X[L]), angle(X0[R], s.X[R]); ts.append(t); out.append([aR - aL, .5 * (aR + aL), 0, 0])
    return dict(p=p, stop=stop, t=ts, r=out, gap=E, seconds=time.time() - t0)
if __name__ == '__main__':
    res = []
    for a in ' '.join(sys.argv[2:]).split(','):
        p = dict(D)
        for q in a.split(): k, v = q.split('='); p[k] = v if k == 'code' else float(v)
        o = main(p); res.append(o); json.dump(res, open(sys.argv[1], 'w')); g = lambda t: np.interp(t, o['t'], [q[0] for q in o['r']]) if o['t'] and o['t'][-1] > t - 1e-6 else np.nan
        print({k: v for k, v in p.items() if v != D[k]}, o['stop'], '%.0fs' % o['seconds'], 'joint angle at t .4 .8 1.2 1.6:', *['%.5f' % g(t) for t in (.4, .8, 1.2, 1.6)], 'mean turn %.5f' % (o['r'][-1][1] if o['r'] else 0), 'most rounds', max([q[2] for q in o['r']] or [0]), 'paid to the law %.1e' % sum(o['gap']), flush=True)
