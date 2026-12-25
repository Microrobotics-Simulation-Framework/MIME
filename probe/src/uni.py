"""growth of a tiny random disturbance on a uniform flow in a periodic box without bodies"""
import sys, json
from tri import *
from lev import Lev as Rig
def run(c, b, n=12, share=.1, m=2, steps=40, rule='FP', shear=False, ang=0.35, dt=.1, seed=0, eps=1e-6, close='none', dbg=0, cons=0, vk=0):
    h = 1./n; V = c*h/dt; nu = b*h*h/dt; Vx = V*np.cos(ang); Vy = V*np.sin(ang)
    r = Rig(n, nu, np.zeros((0, 6)), np.zeros(0), dt, (True, True), share=share, m=m, close=close)
    r.vk = vk
    r.cons = (Vx, Vy) if cons else None
    M, K, _, B = r.build(r.b); r.tc = 0.; g = np.random.default_rng(seed).standard_normal(r.nd)
    if shear: k = r.nu_n; g = np.zeros(r.nd); f = np.random.default_rng(seed).standard_normal(r.NY); g[:k] = np.tile(f, r.NX); Vx = V; Vy = 0.
    else: g, _ = r.solve(M+1e-4*h*h*K/max(nu, 1e-300), B, g*M.diagonal(), r.fixed()); r.done()
    r.vk = vk
    r.cons = (Vx, Vy) if cons else None
    g -= sum((r.unit(q, r.b)@(M@g))*r.unit(q, r.b) for q in (0, 1)); g *= eps*max(V, 1e-3)/np.sqrt(g@(M@g)); bg = Vx*r.unit(0, r.b)+Vy*r.unit(1, r.b); r.u = bg+g; E = [g@(M@g)]; mom = []
    for k in range(steps):
        r.step(rule); d = r.u-bg; mom.append([float(r.unit(q, r.b)@(M@d)) for q in (0, 1)]); E.append(float(d@(M@d)))
        if dbg: print(k, E[-1]/E[0], r.res, flush=True)
        if not E[-1] < (1e-4 if eps < 1e-3 else 100.)*max(V, 1e-3)**2: break
    E = np.array(E); j = len(E)//2; return (E[-1]/E[j])**(1/(len(E)-1-j)), E[-1]/E[0], len(E)-1, float(np.abs(mom).max()/max(V, 1e-3)), max(q[COL.index('raw')] for q in r.log)
if __name__ == '__main__':
    for a in sys.argv[2:]:
        kw = {}
        for kv in a.split(','):
            k, v = kv.split('=')
            try: kw[k] = int(v)
            except ValueError:
                try: kw[k] = float(v)
                except ValueError: kw[k] = v
        g = run(**kw); s = json.dumps(dict(cfg=kw, growth=g[0], total=g[1], steps=g[2], mom=g[3], raw=g[4])); open(sys.argv[1], 'a').write(s+'\n'); print(s, flush=True)
