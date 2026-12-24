import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
import numpy as np, cases25 as C, motion, space as Sp
import soft
out = sys.argv[1]
kw = {k: v for k, v in (a.split('=') for a in sys.argv[2:])}
tc = float(kw.pop('tc'))
sg = int(float(kw.pop('sg')))
p = int(kw.pop('p', 2))
h = float(kw.pop('h', 1))
dt = float(kw.pop('dt', 0.002))
n = int(kw.pop('n', 12))
eps = [float(v) for v in kw.pop('eps', '1e-4,1e-5,1e-6').split(',')]
rs = [float(v) for v in kw.pop('r', '').split(',') if v]
opt = dict(qtol=1e-09, ng=12.0, direct=1)
opt.update({k: float(v) for k, v in kw.items()})
c = dict(C.CASES['S6b.N0.1'])
P0 = c['pose']
t0 = tc - n * dt
z = P0(t0)
SH = [0.0]

def pose(t):
    a = P0(t0 + t)
    b = P0(t0 + t + SH[0]) if t > (n - 0.5) * dt else a
    return (b[0], b[1], a[2], a[3])
c.update(pose=pose, bodies=[C.rigid(C.stadium(2, 4, z[0], z[1]))])
LOG = {}
_imp = motion.implicit

def implicit(o, cm, C_, inside, MU, lab, *a, **k):
    r = _imp(o, cm, C_, inside, MU, lab, *a, **k)
    q, inv, _, nr = o.r
    A = np.bincount(inv, o.W[q], nr) / h ** 2
    LOG.update(np=nr, least=float(A.min()), it=r[2]['iters'], res=r[2]['res'], ok=r[2]['ok'])
    return r
motion.implicit = implicit
t1 = time.time()
sv = out + '.npz'
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
base = dict(dt=dt, steps=n, arm='N0', h=h, scale=h)
q = C.poses('S6b.N0.1')[p]
motion.run(c, q, save=sv, upto=n - 1, **base, **opt)
R = []

def one(e, **o):
    SH[0] = e
    r = motion.run(c, q, load=sv, **base, **{**opt, **o})[0]
    R.append(dict(eps=e, r=o.get('r', 0), F=r['F'][-1], T=r['T'][-1], lev=r['levels'], **LOG))
    print(R[-1], round(time.time() - t1), flush=True)
for e in sorted([-v for v in eps] + eps):
    one(e)
for r_ in rs:
    for e in sorted([-v for v in eps] + eps):
        one(e, direct=0, r=r_)
os.remove(sv)
json.dump(dict(tc=tc, sg=sg, p=p, h=h, dt=dt, n=n, opt=opt, R=R), open(out, 'w'))
print(os.path.basename(out), round(time.time() - t1), 's')
