"""one pose at N = 32: the dense direct solve beside the sparse one with its shift"""
import sys, json
from run import *
sd, N = int(sys.argv[2]), int(sys.argv[3])
k, p = shape(sd)
m = Model(Scene(O0, [body(k, p)], 1 / N), bub=True)
for t in ('p', 'd:0.01'):
    for d in (True, False):
        r = m.solve(t, dense=d)
        print(json.dumps(dict(mode='dense', seed=sd, N=N, tie=t, dense=d, A=r['A'].tolist(), low=r['low'], res=r['res'])), file=open(sys.argv[1], 'a'), flush=True)
