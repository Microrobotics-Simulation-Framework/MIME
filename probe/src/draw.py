"""python draw.py SEED name ..: does the generator run? facts and mesh sizes only, no form is solved"""
import sys, time
from scenes7 import *
from judge import mesh, judge
for nm in sys.argv[2:]:
    t = time.time(); sc, d, pry = get(int(sys.argv[1]), nm, 1., rf=5, marks=0); W = [b.world() for b in sc.b]; M = mesh(W, sc.room, 4., 1., sc.rho**-.5 if sc.rho else None); hi = [float(max(p[:, q].max() for p in W)) for q in (0, 1)]; lo = [float(min(p[:, q].min() for p in W)) for q in (0, 1)]; print(nm, d, 'tri', len(M[1]), 'lo hi', np.round(lo+hi, 2), 'body numbers', [b.nt+b.nq+b.nx for b in sc.b], 'pry' if pry else '', round(time.time()-t, 1), flush=True)
