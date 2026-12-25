import sys, json, numpy as np, model as M
h = float(sys.argv[1]); xc, yc = float(sys.argv[2]), float(sys.argv[3])
m = M.assemble(h, xc, yc)
o = dict(h=h, xc=xc, yc=yc, nu=m['nu'], np=m['np'], vmin=min(x[2] for x in m['info']))
for c in (0, 1e-9, 1e-6):
    r = M.solve(m, c); o['D%g' % c] = r['D']; o['res%g' % c] = r['res']
print(json.dumps(o))
