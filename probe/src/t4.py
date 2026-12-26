"""Test 4 in the plane, second form (the present form has no iterative solver there). python t4.py SCENE GAP H LATTICE"""
import sys, json, os, numpy as np, scenes, zpot
sn, g, h, l = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); os.makedirs('out', exist_ok=True); sc, P, off = scenes.FILM[sn](g); off = (off, np.array([.11, .43]))[l]
r = zpot.rest(sc, h, tuple(off), tell=False); o = dict(test=4, scene=sn, gap=g, h=h, lattice=l, steps=r['iters'], each=r['iters_each'], unknowns=r['unknowns'], matrix=r['matrix'], solver=r['solver']); print(json.dumps(o, default=float)); json.dump(o, open('out/t4_%s_%g_%g_%d.json' % (sn, g, h, l), 'w'), default=float)
