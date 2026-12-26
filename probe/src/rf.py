"""Fitted moving-mesh reference (ref.py: curved quadratic triangles, linear pressure, two-step time rule) for the strip cases of cs.py. python rf.py OUT.json key=value ... , ... : hf (edge at the face), amax (largest area)"""
import sys, json, time, numpy as np, ref, cs
D = dict(cs.D, hf=.15, amax=.2)
def main(p):
    t0 = time.time(); a, b, w, th = p['a'], p['b'], p['w'], p['th']; c = p['L'] / 2 + np.array([.03, -.03]); kw = dict(a=a, b=b, w=w); mu = .1 if p['mu'] < 0 else p['mu']; rb = 2. if p['rhob'] < 0 else p['rhob']; T = p['T'] or 1.6; ax = np.array([np.cos(th), np.sin(th)])
    X, TF, parts, wall = ref.mesh([(('strip', kw), c, th)], [p['L']] * 2, p['hf'], p['amax'], [True]); TS, face, _ = parts[0]; q = (X[TS[:, :3]].mean(1) - c) @ ax; stiff = abs(q) > w if p['case'] != 'tail' else q < -w; G = p['G'] * np.where(stiff, p['ratio'], 1.); acc = np.zeros_like(X); k = np.unique(TS)
    B = dict(c=c, Om=0., rho=rb, face=face, TS=TS, rig=np.zeros(0, int), G=G, lam=p['bulk'] * G, mass=0., inertia=0.); st = cs.outer(p, c, ax)
    if p['case'] == 'joint': z = (X[k] - c) @ ax; acc[k] = p['g'] * (abs(z) - a / 2)[:, None] * np.array([-ax[1], ax[0]])
    s = ref.Ref(X, TF, [B], wall, p['rhof'], mu, st, [acc]); P = [TS[q < -w], TS[q > w]]; Wq = [s.B[0]['w0'][q < -w], s.B[0]['w0'][q > w]]; at = lambda T6, x: np.einsum('qa,tac->tqc', ref.N2, x[T6])
    def turn(T6, wq, x): y0, y = at(T6, s.X0), at(T6, x); m = wq.sum(); y0 = y0 - np.einsum('tq,tqc->c', wq, y0) / m; y = y - np.einsum('tq,tqc->c', wq, y) / m; return float(np.arctan2((wq * (y0[..., 0] * y[..., 1] - y0[..., 1] * y[..., 0])).sum(), (wq * (y0 * y).sum(-1)).sum()))
    J_ = lambda x: turn(P[1], Wq[1], x) - turn(P[0], Wq[0], x)
    if p['case'] == 'swim':
        def fext(x, t):
            f = np.zeros_like(x)
            for T6, wq, sg in zip(P, Wq, (-1, 1)): y = at(T6, x); r = y - np.einsum('tq,tqc->c', wq, y) / wq.sum(); I = (wq * (r ** 2).sum(-1)).sum(); np.add.at(f, T6, sg * p['tau'] * np.sin(2 * np.pi * t / p['per']) / I * np.einsum('tq,qa,tqc->tac', wq, ref.N2, np.stack([-r[..., 1], r[..., 0]], -1)))
            return f
        s.fext = fext
    dt = p['dt']; d = dt / 32; ts = [0.]; J = [0.]; stop = 'end'
    while d < dt * .999: ts.append(ts[-1] + d); d = min(dt, 1.3 * d)
    m = int(np.floor(ts[-1] / dt + 1e-9)) + 1; ts = ts + [dt * m] * (dt * m - ts[-1] > .02 * dt) + [dt * j for j in range(m + 1, int(round(T / dt)) + 1)]
    for u, v in zip(ts[:-1], ts[1:]):
        try: s.step(v - u)
        except RuntimeError as e: stop = repr(e)[:90]; break
        J.append(J_(s.X))
        if time.time() - t0 > p['budget']: stop = 'budget'; break
    return dict(p=p, stop=stop, t=ts[:len(J)], J=J, r=[z[0] for z in s.log], nodes=s.n, seconds=time.time() - t0)
if __name__ == '__main__':
    res = []
    for a in ' '.join(sys.argv[2:]).split(','):
        p = dict(D)
        for q in a.split(): k, v = q.split('='); assert k in D, k; p[k] = v if k in ('case', 'file') else float(v)
        o = main(p); res.append(o); json.dump(res, open(sys.argv[1], 'w')); print({k: v for k, v in p.items() if v != D[k] or k == 'case'}, o['stop'], len(o['t']), 'steps %.0fs' % o['seconds'], o['nodes'], 'J max %.6f last %.6f' % (abs(np.array(o['J'])).max(), o['J'][-1]), np.round(o['r'][-1][:5], 5).tolist() if o['r'] else '', flush=True)
