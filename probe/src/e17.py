"""Corner birth (family a), vertex rows: eigenvalues against the consistent mass."""
import json, numpy as np, model as M
out = open('out/e17.jsonl', 'w')
for d in (-1e-3, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
    m = M.assemble(0.25, *M.birth_pose(d, 52.0, (2.75, 2.0)), vertex=True)
    eg, mm = M.schur_gen(m); ev, _ = M.schur_eigs(m, 0.0)
    out.write(json.dumps(dict(delta=d, evg=[float(e) for e in eg[:4]], mpmin=float(mm), ev=[float(e) for e in ev[:3]], D=M.solve(m, 0.0)['D'])) + '\n'); out.flush()
