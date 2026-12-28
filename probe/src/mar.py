"""a soft body told to follow a bending path by a strong inner drag towards the told speed ("muscle"); force and power each step, form against fitted triangles.
python mar.py OUT PATH rho WHO [opt=..,..]   WHO: ref:q or cl:h"""
import sys, json, time, ast, math, numpy as np, cl, mref, mscene as ms, bench
DT = 1/24; KD = 1000.
def pose(name, t):
    """middle, turn, curvature; t in steps"""
    s = t*DT
    if name == 'flap': return (2.6+.6*s, 2.05+.15*s), .1, .28*math.sin(2*math.pi*s/1.2)
    if name == 'flap2': return (3.3-.5*s, 1.8+.2*s), -.2, -.3*math.sin(2*math.pi*s/1.0+.6)
    if name == 'glide': return (2.6+1.*s, 2.05+.23*s), .1, 0.
    if name == 'arch': return (3.0, 2.1), .1, .25*min(1., s)
SIZE = dict(flap=(1.8, .2), flap2=(1.5, .12), glide=(1.8, .2), arch=(1.8, .05))
def body(name, t, rho, mu=10.): c, th, k = pose(name, t); L, w = SIZE[name]; return bench.body(L, w, c, th, k, dict(ms.mat(mu, rho=rho), k=KD))
def path(name, rho, n):
    o = []
    for i in range(1, n+1):
        b, b0 = body(name, i, rho), body(name, i-1, rho); M, M0 = cl.Map(b), cl.Map(b0); told = lambda X, M=M, M0=M0: (X-M0.forth(np.stack([z[0] for z in M.back(X)], 1)))/DT
        s = bench.scene(name, [b], a=1/DT, rho=rho, noload=True); s['drive'] = [dict(body=0, fun=lambda X, told=told: KD*told(X))]; s['told'] = told; o.append(s)
    return o
def measure(s, r):
    b = s['bodies'][0]; M = cl.Map(b); L, w = np.ptp(M.ref[:, 0]), np.ptp(M.ref[:, 1]); g, q = np.polynomial.legendre.leggauss(8); x = np.concatenate([(np.linspace(-L/2, L/2, 13)[i]+(g+1)*L/24) for i in range(12)]); wx = np.tile(q*L/24, 12); y = g*w/2; wy = q*w/2
    X = M.forth(np.stack([np.repeat(x, 8), np.tile(y, 96)], 1)); W = np.outer(wx, wy).ravel(); v = r.flow(X)[-1]; t = s['told'](X); d = KD*(t-v)*W[:, None]; return [float(d[:, 0].sum()), float(d[:, 1].sum()), float((d*t).sum())]
if __name__ == '__main__':
    out, name, rho, who = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; n = 24; q = float(who.split(':')[1]); opt = {k: ast.literal_eval(v) for k, v in (x.split('=') for x in (sys.argv[5].split(';') if len(sys.argv) > 5 else []))}; n = opt.pop('n', n); old = None; R = []
    for i, s in enumerate(path(name, rho, n)):
        t = time.time(); r = mref.solve(s, q, old) if who[:3] == 'ref' else cl.solve(s, q, old=old, **opt); e = measure(s, r); old = r; e += [i, round(time.time()-t, 1)]+list(r.info.values()); R.append(e); print(e, flush=True); json.dump(dict(path=name, rho=rho, who=who, opt={k: v for k, v in opt.items()}, rows=R), open(out, 'w'))
