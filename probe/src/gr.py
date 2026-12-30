"""gr.py SCENE a=flag|0 t=..: slope of one step's forces (told speeds) with the mover's place along its way: the form's own against differences on a ladder; plus=1.01 plants a wrong own slope"""
import sys, numpy as np, multi as m, sc
o = dict(v.split('=') for v in sys.argv[2:]); d = sc.load(sys.argv[1]); a = d['rho'] / .05 if o.pop('a', 'flag') == 'flag' else 0.; T = [float(v) for v in o.pop('t', '.41,.53,.67').split(',')]; pl = float(o.pop('plus', 1)); s, p, r, _ = sc.form(d, o); V = np.array(r(.5)); v = V.ravel(); W = V.copy()
if not V.any(): raise SystemExit
for t in T:
    q = np.array(p(t), float); F = lambda e: m.held(s, q + e * W, a) @ v; X, Y, A, fr = m.held(s, q, a, full=True); s.rho = a or 1.; s.rb = 0.; _, _, dM, dK = s.assemble(q + 1j * m.EPS * W); g = pl * (Y.T @ (((dM if a else 0) + dK) @ (Y @ v))); f = X @ v; n = [np.linalg.norm(((F(e) - F(-e)) / 2 / e - g)) for e in (1e-3, 1e-4, 1e-5, 1e-6)]; print(sys.argv[1], 'a', a, 't', t, 'slope / force %.3g' % (np.linalg.norm(g) / np.linalg.norm(f)), 'own less differences, % of the slope', ' '.join('%.1e' % (100 * z / max(np.linalg.norm(g), .01 * np.linalg.norm(f))) for z in n), flush=True)
