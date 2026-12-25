"""python fresh.py STATE: a new process loads only the compact state and runs the loop: memory growth against the walk"""
import json
import pickle
import sys
import tracemalloc
import numpy as np
import scipy.linalg as sla
import comp2
from walk import walk, rss, reset_peak, peak

a = np.random.default_rng(0).standard_normal((900, 300))
np.linalg.qr(a.T @ a)
sla.cholesky(a.T @ a)
del a
base = rss()
with open(sys.argv[1], 'rb') as f:
    c, F, G = pickle.load(f)
kept = rss() - base
w = walk(c.parts() + [('loads', [F, G])])
t = sum(v[0] + v[1] for v in w.values())
reset_peak()
comp2.lean_cg(c, F, G, 3)
p = peak() - base
tracemalloc.start()
comp2.lean_cg(c, F, G, 3)
b = tracemalloc.get_traced_memory()[1]
print(json.dumps(dict(walk=t, kept_rss=kept, loop_peak_rss=p, loop_blocks=b, walk_plus_blocks_over_peak=(t + b) / p)))
