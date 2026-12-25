"""python moves.py names h: paths through the frozen module on the example scenes, the interface's own checks"""
import sys, json, numpy as np, zpot, iface
for n in sys.argv[1].split(','):
    sc = iface.examples()[n]; X = iface.points(dict(sc, solids=[]), n=4)[0]; dt = .03
    r = zpot.path(sc, h=float(sys.argv[2]), off=(.21, .37), dt=dt, steps=4, pts=X, every=2); print(n, 'faults', iface.test_path(sc, r, 4, X, 2), 'steps', r['iters'], 'mark', r['warn'].tolist(), 'speed', r['marks'], flush=True)
