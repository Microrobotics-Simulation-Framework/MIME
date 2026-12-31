"""skinref.py: the same scenes in the chart form (R9FLM's lattice, weak law 1e-8), two finenesses: the reference"""
import numpy as np, json, weakmany as wm, multi as m
R = .8
for kind in ('wall', 'duo'):
    for g in (.1, .01, .001):
        for H, h0, q in ((.25, .015, 8), (.125, .0075, 8)):
            B = [m.Disc(R, 1., .5, H, h0=h0, g=.5) for _ in range(1 if kind == 'wall' else 2)]; s = wm.weak(m.Many, 1e-8)((8, 6), H, B, rho=1., rb=0., gs=q, gt=q, gr=q); C = np.array([[3.9, R + g * R, 0.]] if kind == 'wall' else [[3.05, 3.05, 0.], [3.05 + 2 * R + g * R, 3.05, 0]])
            for a in (0., 2000.): J = m.held(s, C, a); print(json.dumps(dict(kind=kind, gap=g, H=H, a=a, n=s.nun, R=np.round(np.diag(J), 5).tolist())), flush=True)
