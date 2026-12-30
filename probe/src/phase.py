"""phase.py RADIUS GAP LEV NA NB PRESS N CONST: bodies still, both rings turned by N random parts of a cell. The true forces don't change."""
import sys, json, os
from gv import *
r, gap, lev, nA, nB, pr, N, co = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]), sys.argv[8] == '1'; g = np.random.default_rng(5); C, E = [], []
ref = json.load(open('refs.json')); os.makedirs('out', exist_ok=True); D = [np.diag(np.array(ref['d%g %g %g' % (r, gap, a)])) for a in (0., 1280.)]
for i in range(N):
    A, B, R = scene(gap, r, lev, nA, nB, ang=(.1+g.uniform()*2*PI/nA, .2+g.uniform()*2*PI/nB)); F = Flow(A, B, R, 'V', 'cubic', press=pr)
    if co: C.append(F.constant(4))
    E.append([100*(np.diag(F.solve(a)['R'])/d-1) for a, d in zip((0., 1280.), D)])
E = np.array(E); d = dict(r=r, gap=gap, lev=lev, nA=nA, nB=nB, press=pr, N=N, lo=E.min(0).round(4).tolist(), hi=E.max(0).round(4).tolist())
if co: C = np.array(C)[:, 1:]; d.update(cmin=C.min(0).round(5).tolist(), cmax=C.max(0).round(5).tolist(), cmed=np.median(C, 0).round(5).tolist(), ripple=(E.max(0)-E.min(0)).round(4).tolist())
print(json.dumps(d), flush=True); open('out/phase.jsonl', 'a').write(json.dumps(d)+'\n')
