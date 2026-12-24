import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
if 'first=1' in sys.argv:
    sys.modules['space'] = __import__('space1')
import numpy as np, cases25 as C, motion, space as Sp
import soft
out = sys.argv[1]
kw = {k: v for k, v in (a.split('=') for a in sys.argv[2:])}
own = dict(p=2, t0=1.215, dt=0.002, n=22, both=0, secs=0, case='S6b.N0.1', qk=-1, qd=1.0, xb=0, pc=0, fc=0, drop=0, path=1, skip=0, first=0, watch='-2:-6,-3:3')
for k in own:
    own[k] = type(own[k])(float(kw.pop(k))) if k in kw and k not in ('case', 'watch') else kw.pop(k, own[k])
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

def pieces(o, lab):
    q, inv, _, nr = o.r
    w = o.W[q]
    A = np.bincount(inv, w, nr)
    cell = np.empty(nr, np.int64)
    cell[inv] = o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[q]]
    H_ = o.t.h / 2.0 ** o.t.lev[cell]
    return {(int(l), int(i), int(j)): float(a / b ** 2) for l, (i, j), a, b in zip(o.t.lev[cell], o.t.ij[cell], A, H_)}

def implicit(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0=None, old=None):
    if own['drop']:
        import scipy.sparse as sp
        B_, m_ = o.rows(lab)
        K_ = pieces(o, lab)
        far = int(np.argmax([np.hypot(k[1], k[2]) if abs(x - 1) < 1e-09 else 0 for k, x in K_.items()]))
        on_ = np.ones(len(m_))
        on_[3 * far] = 0
        B_ = (sp.diags(on_) @ B_).tocsr()
        o.rows = lambda l: (B_, m_)
        own['far'] = list(list(K_)[far])
    a, p, z = _imp(o, cm, C_, inside, MU, lab, comp, f.copy(), b.copy(), a0.copy(), fr, opt_, p0, old)
    P = pieces(o, lab)
    nU = o.nU
    row = dict(it=z['iters'], ok=z['ok'], least=z['least'], n=z['n'], np=len(P), small=sorted(P.values())[:3], R=z['react'][-nU:-1].tolist())
    cnt = {(int(i), int(j)): int(k) for (i, j), k in zip(o.t.ij[o.gl], np.diff(o.gp))}
    row['N'] = len(o.W)
    row['ev'] = Sp.CNT['ev']
    row['watch'] = [cnt.get(c, 0) for c in WATCH]
    row['cpu'] = time.process_time()
    row['sw'] = Sp.CNT.get('sw', 0)
    if last:
        row['new'] = [[*k, P[k]] for k in P if k not in last['P']]
        row['gone'] = [[*k, last['P'][k]] for k in last['P'] if k not in P]
    B, m = (z['B'], z['m'])
    v = (B @ a - b).reshape(-1, 3)
    g = v / np.sqrt(m.reshape(-1, 3))
    j = np.argsort(-np.abs(g[:, 0]))[:3]
    A = list(P.values())
    row['div'] = [[float(g[i, 0]), A[i]] for i in j]
    if own['both']:
        a2, p2, z2 = _imp(o, cm, C_, inside, MU, lab, comp, f.copy(), b.copy(), a0.copy(), fr, dict(opt_, direct=1), None, old)
        row['Rd'] = z2['react'][-nU:-1].tolist()
        row['resd'] = z2['res']
        d = o.val(a) - o.val(a2)
        row['du'] = float(np.sqrt(o.W @ (d ** 2).sum(1)))
    last['P'] = P
    LOG.append(row)
    return (a, p, z)
motion.implicit = implicit
c = dict(C.CASES[own['case']])
P0 = PATH[int(own['path'])]
z = P0(own['t0'])
c.update(pose=lambda t: P0(own['t0'] + t), bodies=[C.rigid(C.stadium(2, 4, z[0], z[1]))])
t1 = time.time()
r = motion.run(c, C.poses('S6b.N0.1')[own['p']], dt=own['dt'], steps=own['n'], arm=arm, budget=own['secs'], **opt)[0]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(dict(own=own, arm=arm, opt=opt, t=[own['t0'] + v for v in r['t']], F=r['F'], T=r['T'], ok=r['stop_reached'], tres=r['transport_residual'], levels=r['levels'], log=LOG), open(out, 'w'))
print(os.path.basename(out), len(r['F']), 'steps ok', r['stop_reached'], round(time.time() - t1), 's', r['peak_GB'], 'GB')
