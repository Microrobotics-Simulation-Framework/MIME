"""lattice events: the lattice is placed so that a line passes a special point by +-eps (the exact answer does not change); and gap sweeps"""
import sys, json, os
import numpy as np
import fx
from run import case


def reads(discs, box, sx, sy, arms, fixed=()):
    kinds = ''.join(sorted({a[1] for a in arms if a != 'S'})); ms = sorted({int(a[2:].split('*')[0]) for a in arms if len(a) > 2})
    asm = fx.assemble(discs, box, 1.0, sx, sy, kinds, ms, 'S' in arms)
    return {a: np.array(fx.solve(asm, a, fixed)['R']) for a in arms}


def dist(A, B):
    w = np.linalg.eigvals(np.linalg.solve(B, A)).real
    return float(np.abs(w - 1).max())


mode = sys.argv[1]; name = sys.argv[2]; arms = sys.argv[4].split(','); os.makedirs('out', exist_ok=True); out = []
fixed = (1,) if name == 'cor' else ()
if mode == 'event':
    g = float(sys.argv[3]); discs, box = case(name, g); cx, cy, R = discs[0]
    ev = dict(pole=(0.37, (cy - R) % 1), throat=(cx % 1, 0.21), side=((cx + R) % 1, 0.21), top=(0.37, (cy + R) % 1))
    for e, (sx, sy) in ev.items():
        for eps in (1e-3, 1e-5, 1e-7):
            d = (0, eps) if e in ('pole', 'top') else (eps, 0)
            a = reads(discs, box, sx + d[0], sy + d[1], arms, fixed); b = reads(discs, box, sx - d[0], sy - d[1], arms, fixed)
            r = {k: dist(a[k], b[k]) for k in arms}; out.append(dict(event=e, eps=eps, jump=r))
            print(name, g, e, eps, ' '.join('%s %.1e' % (k, v) for k, v in r.items()), flush=True)
else:
    lo, hi, n = (float(q) for q in sys.argv[3].split(','))
    for g in np.geomspace(hi, lo, int(n)):
        discs, box = case(name, g); r = reads(discs, box, 0.37, 0.21, arms, fixed)
        out.append(dict(g=g, R={k: v.tolist() for k, v in r.items()})); print(g, [float(r[k][1, 1]) for k in arms], flush=True)
json.dump(out, open('out/%s_%s_%s.json' % (mode, name, sys.argv[3].replace(',', '_')), 'w'))
