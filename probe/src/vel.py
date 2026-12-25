"""velocity in the slots of a comb over a film, against the fitted reference's own nodes; worst of the three unit motions, % of the largest reference velocity there"""
import sys, json, math, numpy as np
import ref, zl
from err0 import err
rng = np.random.default_rng(0)
for c in sys.argv[1].split(','):
    kind, g, h, th = c.split(':'); g, h = float(g), float(h); Rf, _ = ref.solve(kind, g, r=1.35, hm=.12, eps=.06); X, Y, V, wet = (ref.LAST[k] for k in ('X', 'Y', 'V', 'wet'))
    S = zl.scene.scene(kind, g)[1][0]; y1 = g + .8; sl = {}; w = S[4, 0] - S[1, 0] if kind.startswith('comb') else 0
    a0, a1 = S[1, 0], S[4, 0]; ins = wet & (X > a0 + 1e-9) & (X < a1 - 1e-9) & (Y < y1 - 1e-9)
    sl['mouth'] = ins & (Y > g) & (Y < g + .5 * w); sl['deep'] = ins & (Y > g + .5 * w); sl['film'] = wet & (Y > 1e-9) & (X > S[0, 0] + .1) & (X < S[1, 0] - .1) & (Y < g - 1e-9); sl['open'] = wet & (X > .1) & (X < 6.9) & (Y < 4.9) & (Y > g + 1.6)
    for ver, L in [q.split('/') for q in sys.argv[2].split(',')]:
        zl.BETA, zl.MAXW = 0., .5; Z = zl.assemble(kind, g, h, math.radians(float(th)), (.37, .21), ver, int(zl.os.environ.get('NQ', 8)), 1., float(zl.os.environ.get('SMALL', .03))); R, n = zl.solve(Z, range(Z['m']) if L == 'RIM' else zl.lists([L], Z['m'])[L], float(zl.os.environ.get('RIDGE', 1e-12))); o = dict(kind=kind, g=g, h=h, th=th, ver=ver, L=L, n=n, force=np.round(err(R, Rf), 2).tolist())
        for k, m in sl.items():
            i = np.flatnonzero(m); i = rng.permutation(i)[:300]; u = zl.velocity(Z, X[i], Y[i]); r = V[:, i]; d = np.sqrt(((u - r) ** 2).sum(0)).max(0); o[k] = (100 * d / np.sqrt((r ** 2).sum(0)).max(0)).round(2).tolist()
        print(json.dumps(o), flush=True); open('vel.jsonl', 'a').write(json.dumps(o) + '\n')
