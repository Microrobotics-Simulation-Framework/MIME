"""rest on the lattice from a start near rest: the mesh alone's answer lifted by `up` s (declared start), then the fluid form unchanged.  python rest.py OUT.json up=1 (options of one.py)"""
import sys, json, numpy as np, one, ref as Re, law as La, cases25 as C
a = sys.argv[2:]; up = 1.
for z in [q for q in a if q.startswith('up=')]: up = float(z[3:]); a.remove(z)
o = Re.args(a, one.DEF); b, P, pm, dep, s, p0 = Re.params(o); R = o['R']; Hc = min(o['Hs'] * s, o['Hbmax'] * b)
q = dict(Re.DEF, R=R, bR=o['bR'], sig=o['sig'], Hb=Hc / b, grow=o['grow'], Hmax=o['Hmax'], half=o['half'], tie=1e-9, g0=3.); x, st = Re.solve3(q)
X = La.graded_disc(R, Hc, o['half'] * b, o['grow'], o['Hmax'] * R)[0]; assert X.shape == x.shape and np.abs(X - x).max() < 3 * dep, 'meshes differ'
M = one.M; sc = M.Scene(dict(eq='ns', rho=1., box=C.box(-o['wide'] * R, o['wide'] * R, 0., o['high'] * R, left='t', right='t', top='t'), bodies=[C.rigid(C.disc((0., R), R)) if hasattr(C, 'rigid') else dict(kind='rigid', curves=[C.disc((0., R), R)], c=np.array([0., R]))]), (o['ox'], o['oy'], o['rot']), dict(M.OPT, h=o['h']))
ts = 4 * o['mu'] * b ** 3 / (P * (2.4 * s) ** 2); y = sc.f.X(x + [0, up * s]); f0 = sys.argv[1] + '.npz'; np.savez(f0, x=y, v=np.zeros_like(y), t=0., dt=o['dt0'] * ts / o['grow_t'], ang=0., done=0, kk=1); o['load'] = f0
old = one.stats_
def stats_(*z):
    try: return old(*z)
    except Exception: return {k: float('nan') for k in ('load', 'beff', 'bhalf', 'peak', 'gc', 'xc')}
one.stats_ = stats_; r = one.run(o); e = r['end']; r['alone'] = {k: float(v) for k, v in st.items() if k in ('beff', 'peak', 'gc', 'gmin', 'load')}; r['opt'].pop('load'); json.dump(r, open(sys.argv[1], 'w'), default=float); print('alone', r['alone']); print('lattice', {k: e[k] for k in ('beff', 'peak', 'gc', 'gmin', 'share', 'film', 'closure', 't', 'leak')}, r['stop'])
