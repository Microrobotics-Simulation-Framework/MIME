"""2-D: too-stiff variants of P (functions removed, rows kept) and a finer reference.  python sw3.py IDX -> out/3_IDX.json"""
import numpy as np, json, sys, os
import film2d as f
idx = int(sys.argv[1]); os.makedirs('out', exist_ok=True); a = 1.0
cases = [dict(g0=g0, eps=eps, ratio=ratio, H=0.25, sh=0.013) for g0 in (0.005, 0.02) for (eps, ratio) in ((0.0, 4), (0.3, 4), (0.3, 2), (0.3, 1), (0.15, 4))]
cases += [dict(g0=0.005, eps=0.3, ratio=0.25 / H, H=H, sh=0.013) for H in (0.0625, 0.03125)]
c = cases[idx]; lam = c['H'] * c['ratio']; G = f.wavy(c['g0'], c['eps'], lam, 0.3)
lv = f.leaves_uniform(-a, a, c['H'], c['sh']); lv2 = f.leaves_uniform(-a, a, c['H'] / 2, c['sh']); n = len(lv); out = dict(c)
out['P'], out['Pres'] = f.solve_P(G, lv, lam); out['P2'] = f.solve_P(G, lv2, lam)[0]
out['P_nj1'], out['res_nj1'] = f.solve_P(G, lv, lam, nj=1); out['P2_nj1'] = f.solve_P(G, lv2, lam, nj=1)[0]
out['P_d4'], out['res_d4'] = f.solve_P(G, lv, lam, dropmid=tuple(range(1, n, 4))); out['P2_d4'] = f.solve_P(G, lv2, lam, dropmid=tuple(range(1, 2 * n, 4)))[0]
out['P_d1'], out['res_d1'] = f.solve_P(G, lv, lam, dropmid=tuple(range(n))); out['P2_d1'] = f.solve_P(G, lv2, lam, dropmid=tuple(range(2 * n)))[0]
out['S'] = f.solve_S(G, lv, lam); gl = f.grade_ends(lv, c['g0'] / 4)
out['D'] = f.solve_D(G, gl, lam)[0]; out['D1'] = f.solve_Dm(G, gl, lam, m=1)[0]; out['D3'] = f.solve_Dm(G, gl, lam, m=3)[0]
Hf = min(c['H'], lam) / 8; lvf = f.leaves_uniform(-a, a, Hf, c['sh']); glf = f.grade_ends(lvf, c['g0'] / 8)
out['Sfine5'] = f.solve_S(G, lvf, lam, nj=5); out['Sfine7'] = f.solve_S(G, lvf, lam, nj=7); out['Dfine3'] = f.solve_Dm(G, glf, lam, m=3)[0]; out['Dfine5'] = f.solve_Dm(G, glf, lam, m=5)[0]
print(json.dumps(out)); json.dump(out, open('out/3_%d.json' % idx, 'w'))
