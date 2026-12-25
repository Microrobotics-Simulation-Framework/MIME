"""A thin lens at a concave wall: fluid inside a disc whose top is at a lattice line + delta."""
import sys, json, numpy as np, model as M
M.CAV = True
M.R = 1.1
h = 0.25; xcs = float(sys.argv[1]); tag = sys.argv[2]
neg = [-2e-3, -1.75e-3, -1.5e-3, -1.25e-3, -1e-3, -5e-4, -2e-4, -1e-4, -1e-5, -1e-6]
pos = [10 ** (-k / 2) for k in range(14, 3, -1)]
out = open(f'out/e16_{tag}.jsonl', 'w')
for d in neg + pos:
    row = dict(delta=d)
    for vert in (False, True):
        m = M.assemble(h, xcs, 2.75 - M.R + d, vertex=vert); r = M.solve(m, 0.0); k = 'v' if vert else 'p'
        row['D' + k] = r['D']; row['res' + k] = r['res']; row['np' + k] = m['np']
        row['vmin'] = min(x[2] for x in m['info']); row['box'] = sum(1 for x in m['info'] if x[3])
        if d in (-1e-3, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            ev, _ = M.schur_eigs(m, 0.0); row['ev' + k] = [float(e) for e in ev[:3]]
            if vert:
                eg, mm = M.schur_gen(m); row['evg'] = [float(e) for e in eg[:4]]; row['mpmin'] = float(mm)
    out.write(json.dumps(row) + '\n'); out.flush()
