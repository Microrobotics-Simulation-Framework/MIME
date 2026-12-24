import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
if 'first=1' in sys.argv:
    sys.modules['space'] = __import__('space1')
import numpy as np, cases25 as C, motion, space as Sp
import soft
out = sys.argv[1]
kw = {k: v for k, v in (a.split('=') for a in sys.argv[2:])}
own = dict(p=2, t0=1.215, dt=0.002, n=22, both=0, secs=0, case='S6b.N0.1', qk=-1, qd=1.0, xb=0, pc=0, fc=0, drop=0, path=1, skip=0, first=0, watch='-2:-6,-3:3', rho=1.0, eq='ns', nb=0, tw=0, sm=0.0)
for k in own:
    own[k] = type(own[k])(float(kw.pop(k))) if k in kw and k not in ('case', 'watch', 'eq') else kw.pop(k, own[k])
Sp.XB = int(own['xb'])
Sp.PIECE = int(own['pc'])
Sp.FACE = int(own['fc'])
Sp.RULE = None if own['qk'] < 0 else (int(own['qk']), own['qd'])
WATCH = [tuple(map(int, z.split(':'))) for z in own['watch'].split(',') if z]
arm = kw.pop('arm', 'N0')
opt = {k: float(v) for k, v in kw.items()}
LOG = []
last = {}
motion.SKIP = int(own['skip'])
from paths import PATH
_imp = motion.implicit
BORN = {}
STEPN = [0]
FR = __import__('model').Frame(C.poses('S6b.N0.1')[own['p']], 1.0)

def plist(o, lab):
    q, inv, _, nr = o.r
    w = o.W[q]
    A = np.bincount(inv, w, nr)
    cell = np.empty(nr, np.int64)
    cell[inv] = o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[q]]
    H_ = o.t.h / 2.0 ** o.t.lev[cell]
    out, seen = ([], {})
    for l, (i, j), a, b in zip(o.t.lev[cell], o.t.ij[cell], A, H_):
        k = (int(l), int(i), int(j))
        seen[k] = seen.get(k, -1) + 1
        out.append(((*k, seen[k]), float(a / b ** 2)))
    return out

def zero(B_, idx):
    import scipy.sparse as sp
    on_ = np.ones(B_.shape[0])
    on_[[3 * i for i in idx]] = 0
    return (sp.diags(on_) @ B_).tocsr()

def implicit(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0=None, old=None):
    B0, m0 = o.rows(lab)
    PL = plist(o, lab)
    keys = [k for k, _ in PL]
    P = dict(PL)
    assert B0.shape[0] == 3 * len(keys)
    o.rows = lambda l: (B0, m0)
    STEPN[0] += 1
    n = STEPN[0]
    nU = o.nU
    tw = None
    b = b.copy()
    for k in list(BORN):
        if k not in P:
            del BORN[k]
    born = [k for k in keys if last and k not in last['P']]
    for k in born:
        BORN[k] = dict(n=n, g=0.0)
    far = int(np.argmax([np.hypot(k[1], k[2]) if abs(x - 1) < 1e-09 else 0 for k, x in PL]))
    own['far'] = list(keys[far])
    if born and (own['tw'] or own['sm'] > 0):
        idx = [keys.index(k) for k in born]
        Bz = zero(B0, idx + [far])
        o.rows = lambda l: (Bz, m0)
        a2, p2, z2 = _imp(o, cm, C_, inside, MU, lab, comp, f.copy(), b.copy(), a0.copy(), fr, opt_, p0, old)
        g = B0 @ a2
        o.rows = lambda l: (B0, m0)
        for k, i in zip(born, idx):
            BORN[k]['g'] = float(g[3 * i])
        tw = dict(R=z2['react'][-nU:-1].tolist(), g=[float(g[3 * i]) for i in idx], gn=[float(g[3 * i] / np.sqrt(m0[3 * i])) for i in idx], a=a2, ok=z2['ok'], gfar=float(g[3 * far]))
        if own['tw'] == 2:
            Bz = zero(B0, idx)
            o.rows = lambda l: (Bz, m0)
            a3, p3, z3 = _imp(o, cm, C_, inside, MU, lab, comp, f.copy(), b.copy(), a0.copy(), fr, opt_, p0, old)
            o.rows = lambda l: (B0, m0)
            tw['R1'] = z3['react'][-nU:-1].tolist()
    if own['nb'] and BORN:
        Bz = zero(B0, [keys.index(k) for k in BORN] + [far])
        o.rows = lambda l: (Bz, m0)
    elif own['sm'] > 0:
        Bz = zero(B0, [far])
        o.rows = lambda l: (Bz, m0)
        for k, v in BORN.items():
            b[3 * keys.index(k)] = (1 - min(1.0, (n - v['n'] + 1) * own['dt'] / own['sm'])) * v['g']
    a, p, z = _imp(o, cm, C_, inside, MU, lab, comp, f.copy(), b.copy(), a0.copy(), fr, opt_, p0, old)
    row = dict(it=z['iters'], ok=z['ok'], n=z['n'], np=len(P), small=sorted(P.values())[:3], R=z['react'][-nU:-1].tolist(), N=len(o.W), cpu=time.process_time(), sw=Sp.CNT.get('sw', 0), nborn=len(BORN))
    if last:
        row['new'] = [[*k, P[k]] for k in P if k not in last['P']]
        row['gone'] = [[*k, last['P'][k]] for k in last['P'] if k not in P]
    if tw is not None:
        d = o.val(a) - o.val(tw['a'])
        dR = np.array(row['R']) - np.array(tw['R'])
        row['tw'] = dict(null=(np.array(row['R']) - np.array(tw['R1'])).tolist() if 'R1' in tw else None, gfar=tw['gfar'], dR=dR.tolist(), dFw=FR.w(dR[:2]).tolist(), du=float(np.sqrt(o.W @ (d ** 2).sum(1))), dumax=float(np.abs(d).max()), g=tw['g'], gn=tw['gn'], ok=tw['ok'])
    last['P'] = P
    LOG.append(row)
    return (a, p, z)
motion.implicit = implicit
c = dict(C.CASES[own['case']])
c['rho'] = own['rho']
c['eq'] = own['eq']
P0 = PATH[int(own['path'])]
z = P0(own['t0'])
c.update(pose=lambda t: P0(own['t0'] + t), bodies=[C.rigid(C.stadium(2, 4, z[0], z[1]))])
t1 = time.time()
r = motion.run(c, C.poses('S6b.N0.1')[own['p']], dt=own['dt'], steps=own['n'], arm=arm, budget=own['secs'], **opt)[0]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(dict(own=own, arm=arm, opt=opt, t=[own['t0'] + v for v in r['t']], F=r['F'], T=r['T'], ok=r['stop_reached'], tres=r['transport_residual'], levels=r['levels'], log=LOG), open(out, 'w'))
print(os.path.basename(out), len(r['F']), 'steps ok', r['stop_reached'], round(time.time() - t1), 's', r['peak_GB'], 'GB')
