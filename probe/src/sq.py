import sys, json, numpy as np, model as M
M.DIR = 1
h, gap = float(sys.argv[1]), float(sys.argv[2])
o = dict(h=h, gap=gap)
for vert in (False, True):
    m = M.assemble(h, 1.93, 1 + gap, vertex=vert); r = M.solve(m, 0.0)
    o['Dv' if vert else 'Dp'] = r['D']; o['resv' if vert else 'resp'] = r['res']; o['vmin'] = min(x[2] for x in m['info'])
print(json.dumps(o))
