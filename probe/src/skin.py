"""skin.py GAPS LEV N KS CS TURNS OWN [FORM]: A's skin moves by cos(k ..): power (skin speed x skin force), and the approach force it puts on B"""
import sys, json, os
from gv import *
gaps, lev, n, ks, cs, N, own = [float(z) for z in sys.argv[1].split(',')], int(sys.argv[2]), int(sys.argv[3]), [int(z) for z in sys.argv[4].split(',')], [float(z) for z in sys.argv[5].split(',')], int(sys.argv[6]), [int(z) for z in sys.argv[7].split(',')]; fo = sys.argv[8] if len(sys.argv) > 8 else 'E'; os.makedirs('out', exist_ok=True)
for gap in gaps:
    for k in ks:
        for ow in own:
            g = np.random.default_rng(5); E = {}
            for i in range(N):
                u = g.uniform(size=2)*(i > 0)*2*PI/n; A, B, R = scene(gap, 1., lev, n, n, ang=(.1+u[0], .2+u[1])); F = Flow(A, B, R, fo, 'cubic', press='half', skin=(k, ow))
                for c in cs: X = F.solve(0., c)['R']; E.setdefault(c, []).append([X[6, 6], X[6, 4], X[1, 1]])
            for c, e in E.items(): e = np.array(e); d = dict(gap=gap, lev=lev, n=n, k=k, own=ow, form=fo, c=c, N=N, lo=e.min(0).tolist(), hi=e.max(0).tolist()); print(json.dumps(d), flush=True); open('out/skin.jsonl', 'a').write(json.dumps(d)+'\n')
