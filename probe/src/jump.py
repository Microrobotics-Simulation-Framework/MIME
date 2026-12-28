"""False jumps: the same body at many places. python jump.py KIND from to   (places i of 20)"""
import sys, json, numpy as np, soft3 as s3, scene3 as sc
kind = sys.argv[1]
for i in range(int(sys.argv[2]), int(sys.argv[3])):
    t = i / 20
    if kind == 'drift': S = sc.block(100, .35 + .1 * t, 0, (3.87 + t, 3, 3.06 + .6 * t)); q = t
    if kind == 'dense': S = sc.block(100, .35 + .1 * t, 1000, (3.87 + t, 3, 3.06 + .6 * t)); q = t
    if kind == 'sink': q = .3 * (.02 / .3)**t; S = sc.sheet(100, .1, 3., round(q, 6), 0)
    m = s3.Model(S, near='auto', lay=(1,)); m.build(6, 6); m.solve(); row = dict(kind=kind, i=i, q=q, C=np.diag(m.C).tolist(), cross=m.C[0].tolist(), it=m.it); print(json.dumps(row), flush=True); open('jump.jsonl', 'a').write(json.dumps(row) + '\n')
