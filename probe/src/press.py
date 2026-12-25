"""soft disc pushed on a flat wall through a fluid: python press.py OUT.json key=value ..."""
import numpy as np, json, sys, time
import law as La, ref as Re, cases25 as C, con
DEF = dict(R=6., G=1., nu=.3, bR=.2, sig=.1, p0r=10., Hs=1., Hbmax=.05, grow=.3, Hmax=.12, half=1.3, g0d=1., rho=1., mu=1., law='law', transport=0, steps=400, dt0=.02, grow_t=1.15, tend=8., K_film=12, fgam=2., fgrad=2., ntol=1e-22, nit=80, budget=3000., release=0., v0=0., push=1., pull=.2, ox=.37, oy=.21, rot=0., log=1, qtol=1e-4, Q=1, qw=1.)
def setup(o):
    b, P, pm, dep, s, p0 = Re.params(o); Hc = min(o['Hs'] * s, o['Hbmax'] * b); X, T, loop, E = La.graded_disc(o['R'], Hc, o['half'] * b, o['grow'], o['Hmax'] * o['R']); R = o['R']; ts = 4 * o['mu'] * b ** 3 / (P * (2.4 * s) ** 2); X = X + [0, o['g0d'] * dep]
    def read(x, L, f, y): r = La.stats(X, x, FL(L, f), P, b, pm) if L.mode != 'off' and L.gaps(y)[0].min() > 0 else {}; g = L.gaps(y)[0]; q = L.p0 * La.pressure(np.maximum(g, 1e-300) / L.s); r.update(share=float(L.w @ q) / P, gmin=float(g.min()) / s, sink=float(x[:, 1].mean()) / dep); return r
    class FL:                                                          # the law read in world axes (for the statistics only)
        def __init__(z, L, f): z.L, z.f = L, f; z.p0, z.s, z.w, z.N = L.p0, L.s, L.w, L.N
        def gaps(z, x): return z.L.gaps(z.f.X(x))
    case = dict(eq='ns', rho=o['rho'], box=C.box(-2.2 * R, 2.2 * R, 0., 3.2 * R, left='t', right='t', top='t'), bodies=[C.soft(C.disc((0., R), R), o['nu'], o['G'], o['rho'])], dt=o['dt0'] * ts, T=1., mesh=(X, T, [loop]), push=(0., -P * o['push']), pair=dict(walls=[(np.zeros(2), np.array([0., 1.]))], p0=p0, s=s, read=read)); case['bodies'][0]['R'] = R; case['reset'] = o['release'] * ts
    if o['v0']: case.update(V0=(0., -o['v0']), Om0=0.); case['bodies'][0]['c'] = np.array([0., R + o['g0d'] * dep])
    if o['release'] > 0: case['ramp'] = lambda t: 1. if t < o['release'] * ts else -o['pull']
    return case, ts, dict(b=b, P=P, pm=pm, depth=dep, s=s, p0=p0, tstar=ts, nodes=len(X), elements=len(T), faces=len(E))
if __name__ == '__main__':
    o = Re.args(sys.argv[2:], DEF); case, ts, info = setup(o); print(info, flush=True); pose = (o['ox'], o['oy'], o['rot'])
    r = con.run(case, pose, dt=o['dt0'] * ts, dt0=o['dt0'] * ts, grow_t=o['grow_t'], steps=o['steps'], tend=o['tend'] * ts, law=o['law'], transport=o['transport'], K_film=o['K_film'], fgam=o['fgam'], fgrad=o['fgrad'], ntol=o['ntol'], nit=o['nit'], budget=o['budget'], log=o['log'], qtol=o['qtol'], Q=o['Q'], qw=o['qw'], mu=o['mu'], save=sys.argv[1].replace('.json', '.npz'))
    r.pop('x0', None); r.update(info=info, set=o); json.dump(r, open(sys.argv[1], 'w'), default=float); print(r['stop'], r['steps'], r['seconds'], r['peak_GB'])
