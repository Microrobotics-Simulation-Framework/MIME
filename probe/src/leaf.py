"""leaf.py CASE WET [kcut]: the leaf whose wet share is nearest WET: its piece, its functions, and the patches that cut functions there"""
import sys
import numpy as np
import levels
from disc import Disc
from levels import Solver
from sep import case
name, wet0 = sys.argv[1], float(sys.argv[2])
if len(sys.argv) > 3:
    levels.KCUT = float(sys.argv[3])
calls = []
old = levels.Level.local


def local(s, C, cs, rows, Q, restore=False):
    out = old(s, C, cs, rows, Q, restore)
    A = s.root(C, cs)[0]
    c = np.linalg.norm(A, axis=0)
    sa = np.linalg.svd(A / np.where(c > 0, c, 1), compute_uv=False)
    calls.append((s.K, tuple(int(x) for x in cs), np.array(C), sa / sa[0], dict(out[3])))
    return out


levels.Level.local = local
dc = Disc(case(name))
QS = [l.q for l in dc.leaves]
dc.assemble()
sv = Solver(dc, lambda *a: None)
wet = np.array([l.vol / l.h**3 for l in dc.leaves])
i = int(np.argmin(abs(np.log(wet / wet0))))
lf = dc.leaves[i]
cf = dc.cell(lf.k, lf.I)
P, W = QS[i]
c = (P * W[:, None]).sum(0) / W.sum()
X = (P - c) * np.sqrt(W / W.sum())[:, None]
ev, evec = np.linalg.eigh(X.T @ X)
print(name, 'leaf', i, 'level', lf.k, 'wet share %.3e' % wet[i], 'points', len(W), 'cell side', lf.h)
print(' own box over the cell side', lf.l / lf.h, 'box volume over the cell %.2e' % np.prod(lf.l / lf.h), 'piece over its box %.3f' % (lf.vol / np.prod(lf.l)))
print(' piece: principal half-widths over the cell side', np.sqrt(ev) / lf.h, 'thinnest axis', evec[:, 0])
print(' shared nodes', len(cf.sh), 'own functions', len(cf.ow), 'faces forced to zero', cf.zero.tolist(), 'degrees', cf.deg.tolist())
r = dc.rig
print(' distance of the cell centre to the inner sphere %.3e, to the outer wall %.3e (cell sides)' % ((np.linalg.norm(lf.x0 + lf.h / 2 - r.C0) - 3) / lf.h, (7 - np.linalg.norm(lf.x0 + lf.h / 2 - r.C1)) / lf.h))
D = dc.D[i]
cn = np.linalg.norm(D, axis=0)
s = np.linalg.svd(D / np.where(cn > 0, cn, 1), compute_uv=False)
print(' leaf root, own column scale: singular values over the largest:', ' '.join('%.0e' % v for v in s / s[0]))
no = 3 * len(cf.ow)
if no:
    Do = D[:, -no:]
    s = np.linalg.svd(Do / np.linalg.norm(Do, axis=0), compute_uv=False)
    print(' own functions alone:', ' '.join('%.0e' % v for v in s / s[0]))
lv0 = sv.lv[0].K
for K, cs, C, sa, info in calls:
    if K == lv0 and i in cs and (info['cut'] or sa[-1] < 1e-8):
        nb = [(dc.leaves[j].k, '%.1e' % wet[j]) for j in cs]
        print(' patch of cells', nb, 'functions', len(C), 'cut', info['cut'], 'smallest kept %.1e largest cut %.1e' % (info['smin'], info['sdrop']), 'rows rank', info.get('rk'), 'tail of singular values:', ' '.join('%.0e' % v for v in sa[-8:]))
tot = [(K, info['cut'], info['sdrop'], info['smin']) for K, cs, C, sa, info in calls if info['cut']]
print(' all patches with a cut:', len(tot), 'by level', {k: sum(1 for t in tot if t[0] == k) for k in sorted({t[0] for t in tot})}, 'cut values between 1e-16 and 1e-10 (not rounding):', sum(1 for K, cs, C, sa, info in calls for v in sa if 1e-16 < v < 1e-10))
