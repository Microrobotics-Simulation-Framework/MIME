"""a hole that closes: two bars in a row, middle gap g, a third body pushes fluid at the gap. Flow through the gap against the fitted triangles and against g^3. python hole.py OUT KIND h opts"""
import sys, json, time, ast, numpy as np, cl, mref, mscene as ms, bench
def scene(g, soft):
    m = (lambda: dict(ms.mat(10.), k=300.)) if soft else (lambda: ms.mat(None)); b = [bench.body(1.9, .5, (3.1-g/2-.95, 2.2), 0., 0., m()), bench.body(1.9, .5, (3.1+g/2+.95, 2.2), 0., 0., m()), bench.body(1.2, .3, (3.0, 1.1), .1, 0., ms.mat(None))]
    return bench.scene('hole', b, given=[None, None, [0., 1., 0.]] if soft else [[0., 0., 0.]]*2+[[0., 1., 0.]], noload=True)
def flux(r, g):
    x, w = np.polynomial.legendre.leggauss(12); e = np.r_[0, .5**np.arange(6, 0, -1)]*g; T = np.unique(np.r_[e, g-e]); X = np.concatenate([a+(b-a)*(x+1)/2 for a, b in zip(T[:-1], T[1:])]); W = np.concatenate([w*(b-a)/2 for a, b in zip(T[:-1], T[1:])]); P = np.stack([3.1-g/2+X, 0*X+2.2], 1); return float((r.flow(P)[-1][:, 1]*W).sum())
if __name__ == '__main__':
    out, kind, h = sys.argv[1], sys.argv[2], float(sys.argv[3]); opt = {k: ast.literal_eval(v) for k, v in (x.split('=') for x in (sys.argv[4].split(';') if len(sys.argv) > 4 else []))}; R = []
    G = opt.pop('G', None) or (.5*np.array([1.25**-k for k in range(0, 54)])).tolist(); every = opt.pop('every', 4)
    for n, g in enumerate(G):
        sc = scene(g, kind == 'soft'); f = cl.solve(sc, h, **opt); d = dict(g=g, q=flux(f, g), F=f.F[2].tolist(), i=f.info)
        if n % every == 0 and g > .004: r = mref.solve(sc, .5); d.update(qr=flux(r, g), Fr=r.F[2].tolist())
        R.append(d); print(json.dumps(d), flush=True); json.dump(R, open(out, 'w'))
