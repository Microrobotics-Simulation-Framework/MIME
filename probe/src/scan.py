"""Random poses: least eigenvalue of the rows' Schur complement, rows by vertex and rows by piece."""
import sys, json, numpy as np, model as M
seed, n, h = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
rng = np.random.default_rng(seed)
out = open('out/scan_%d.jsonl' % seed, 'w')
for k in range(n):
    xc = rng.uniform(1.1, 2.9); gap = float(np.exp(rng.uniform(np.log(0.02), np.log(1.4)))); yc = 1 + gap
    mv = M.assemble(h, xc, yc, vertex=True); rv = M.solve(mv, 0.0); evv, _ = M.schur_eigs(mv, 0.0)
    mp = M.assemble(h, xc, yc); rp = M.solve(mp, 0.0); evp, _ = M.schur_eigs(mp, 0.0)
    V = np.array([x[2] for x in mp['info']]) * h * h
    md = np.abs((mv['Bp'] @ rv['u'] - mv['gp'])[0::3]) / np.sqrt(V)
    out.write(json.dumps(dict(xc=xc, gap=gap, Dv=rv['D'], Dp=rp['D'], lv=[float(e) for e in evv[:3]], lp=[float(e) for e in evp[:3]],
                              vmin=float(V.min() / h / h), hatmin=float(mv['vmass'].min()), mdmax=float(md.max()),
                              mdrms=float(np.sqrt((V * md ** 2).sum() / V.sum())), resv=rv['res'], resp=rp['res'])) + '\n'); out.flush()
