"""2-D sweep: python sw2.py GROUP IDX -> out/2d_GROUP_IDX.json."""
import numpy as np, json, sys, os
import film2d as f
grp, idx = sys.argv[1], int(sys.argv[2]); os.makedirs('out', exist_ok=True)
a = 1.0; cases = []
if grp == 'wavy':
    for g0 in (0.02, 0.005, 0.00125):
        for eps in (0.3, 0.15):
            for ratio in (4, 2, 1, 0.5, 0.25):
                cases.append(dict(g0=g0, eps=eps, ratio=ratio, H=0.25, sh=0.013))
elif grp == 'conv':
    for H in (0.5, 0.25, 0.125, 0.0625, 0.03125):
        cases.append(dict(g0=0.005, eps=0.3, ratio=0.25 / H, H=H, sh=0.013))
elif grp == 'flat':
    for g0 in (0.05, 0.02, 0.005):
        cases.append(dict(g0=g0, eps=0.0, ratio=4, H=0.25, sh=0.013))
c = cases[idx]; lam = c['H'] * c['ratio']; G = f.wavy(c['g0'], c['eps'], lam, 0.3)
out = dict(c); out['reyn'] = f.reynolds(G, -a, a)
for tag, H in (('', c['H']), ('2', c['H'] / 2)):
    lv = f.leaves_uniform(-a, a, H, c['sh'])
    out['P' + tag], out['Pres' + tag] = f.solve_P(G, lv, lam)
    out['S' + tag] = f.solve_S(G, lv, lam)
    out['D' + tag], out['Dcheck' + tag] = f.solve_D(G, f.grade_ends(lv, c['g0'] / 4), lam)
# a fine bracket as the reference with its own error
Hf = min(c['H'], lam) / 8; lv = f.leaves_uniform(-a, a, Hf, c['sh'])
out['Sfine'] = f.solve_S(G, lv, lam); out['Sfine5'] = f.solve_S(G, lv, lam, nj=5); out['Dfine'] = f.solve_D(G, f.grade_ends(lv, c['g0'] / 4), lam)[0]; out['Hf'] = Hf
out['A'] = f.solve_A(G, f.leaves_uniform(-a, a, c['H'], c['sh']), lam)[0]
print(json.dumps(out)); json.dump(out, open('out/2d_%s_%d.json' % (grp, idx), 'w'))
