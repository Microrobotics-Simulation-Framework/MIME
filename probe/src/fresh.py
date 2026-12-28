"""fresh scenes from a seed drawn after the freeze. python fresh.py rest|step|path OUT SEED N [opts]"""
import sys, json, time, ast, math, numpy as np, cl, mref, mscene as ms, bench, mar
def one(r, m, box=(1.6, 4.4, 1.4, 2.6), k=None, th=None):
    L, t = r.uniform(.8, 2.), 10**r.uniform(-1.3, -.25); t = min(t, .6*L); return bench.body(L, t, (r.uniform(*box[:2]), r.uniform(*box[2:])), r.uniform(-.6, .6) if th is None else th, r.uniform(-.28, .28) if k is None else k, m)
def inside(b): P = np.array(b['poly']); return P[:, 0].min() > .25 and P[:, 0].max() < 5.75 and P[:, 1].min() > .25 and P[:, 1].max() < 3.75
def clash(a, b): A, B = np.array(a['poly']), np.array(b['poly']); return ms.inpoly(A, B).any() or ms.inpoly(B, A).any() or not (ms.segd(A, B).min() > 1e-6)
def soft(r): return ms.mat(10**r.uniform(0, 4))
def rest(seed, n, a=0., rho=1.):
    r = np.random.default_rng(seed); o = []
    while len(o) < n:
        i = len(o); two = i % 2
        if not two:
            b = one(r, soft(r))
            if inside(b): o.append(bench.scene('one%d' % i, [b], a=a, rho=rho))
        else:
            g = 10**r.uniform(-2.5, -.3); th = r.uniform(-.3, .3); rigid = r.random() < .5; A = one(r, ms.mat(None) if rigid else soft(r), (2.5, 3.5, 1.2, 1.7), 0. if rigid else None, th); B = one(r, soft(r), (0, 1e-9, 0, 1e-9), None, th+r.uniform(-.35, .35)*(r.random() < .6)); c = np.array(A['map']['c']); c = c+np.array([math.cos(th), math.sin(th)])*r.uniform(-.5, .5); n_ = np.array([-math.sin(th), math.cos(th)]); lo, hi = 0., 3.; P0 = np.array(B['poly'])
            for _ in range(60):                                                          # slide B off A along the normal until the gap is g
                s = (lo+hi)/2; B['poly'] = (P0+c+n_*s).tolist(); d = -1. if clash(A, B) else cl.gapof(np.array(A['poly']), np.array(B['poly'])); lo, hi = (s, hi) if d < g else (lo, s)
            B['map']['c'] = (np.array(B['map']['c'])+c+n_*s).tolist()
            if inside(A) and inside(B) and not clash(A, B): o.append(bench.scene('two%d_g%.3f_%s' % (i, g, 'rigid' if rigid else 'soft'), [A, B], a=a, rho=rho))
    return o
def path(seed, j):
    """0..: a soft bar moves, turns and bends; odd: beside a held rigid plate that it nears"""
    r = np.random.default_rng([seed, j]); L, t = r.uniform(1.2, 1.9), 10**r.uniform(-1.2, -.6); k0, w, f = r.uniform(.12, .28), 2*math.pi/r.uniform(.9, 1.6), r.uniform(0, 6.3); v = r.uniform(.3, .9)*np.array([1, .3])*r.choice([-1, 1]); c = np.array([3.2, 2.2])-.5*v+r.uniform(-.3, .3, 2); th = r.uniform(-.25, .25); om = r.uniform(-.2, .2); mu = 10**r.uniform(0, 2); rho = 10**r.uniform(0, 3.); plate = j % 2; ge = 10**r.uniform(-1.6, -1.)
    def pose(i): s = i*mar.DT; return c+v*s*(1-.7*plate), th+om*s*(1-plate), k0*math.sin(w*s+f)*(1-.5*plate)
    B = lambda i: bench.body(L, t, *((lambda p: (p[0], p[1], p[2]))(pose(i))), dict(ms.mat(mu, rho=rho), k=mar.KD))
    def off(i, y): b = B(i); b['map']['c'][1] += y; b['poly'] = (np.array(b['poly'])+[0, y]).tolist(); return b
    N = 24
    if plate:                                                                            # lowest point: from .35 down to ge over a plate whose top is y = 1.25
        lows = [np.array(B(i)['poly'])[:, 1].min() for i in range(N+1)]; gap = [ge+(.35-ge)*.5*(1+math.cos(math.pi*i/N)) for i in range(N+1)]; bod = lambda i: off(i, 1.25+gap[i]-lows[i]); pl = bench.body(2.6, .4, (3.1, 1.05), 0., 0., ms.mat(None))
    else: bod = B
    o = []
    for i in range(1, N+1):
        b = bod(i); M, M0 = cl.Map(b), cl.Map(bod(i-1)); told = lambda X, M=M, M0=M0: (X-M0.forth(np.stack([z[0] for z in M.back(X)], 1)))/mar.DT
        s = bench.scene('path%d' % j, [b]+([pl] if plate else []), a=1/mar.DT, rho=rho, given=[None]+([[0., 0., 0.]] if plate else []), noload=True); s['drive'] = [dict(body=0, fun=lambda X, told=told: mar.KD*told(X))]; s['told'] = told; o.append(s)
    return o, dict(L=round(L, 2), t=round(t, 3), mu=round(mu, 1), rho=round(rho, 1), plate=bool(plate), end=round(ge, 3), k=round(k0, 2))
def main():
    kind, out, seed, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; opt = {k: ast.literal_eval(v) for k, v in (x.split('=') for x in (sys.argv[5].split(';') if len(sys.argv) > 5 and sys.argv[5] else []))}; h = opt.pop('h', 1.); R = []
    if kind == 'path':
        S, info = path(seed, int(n)); q = opt.pop('ref', None); old = None
        for i, s in enumerate(S): t = time.time(); r = mref.solve(s, q, old) if q else cl.solve(s, h, old=old, **opt); old = r; R.append(mar.measure(s, r)+[i, round(time.time()-t, 1)]+list(r.info.values())); print(R[-1], flush=True); json.dump(dict(info=info, rows=R), open(out, 'w'))
        return
    a, b = map(int, n.split(':'))
    for i, s in enumerate(rest(seed, b, *((24., 10**(1+(seed % 3))) if kind == 'step' else ()))):
        if i < a: continue
        t = time.time(); f = cl.solve(s, h, **opt); sec = time.time()-t; d = dict(s=s['name'], h=h, sec=round(sec, 1), i=f.info)
        try: d.update(bench.score(s, f, bench.ref(s, .6)))
        except Exception as e: d['refused'] = repr(e)[:200]
        R.append(d); print(json.dumps(d), flush=True); json.dump(R, open(out, 'w'))
if __name__ == '__main__': main()
