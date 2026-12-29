"""python go2.py SCENE HOUT HEDGE HFACE: solve.py on scenes.json; also checks the solid against the written place formula"""
import sys, json, numpy as np, arcs, solve as TR
from ngsolve import *
if __name__ == '__main__':
    a = sys.argv
    if a[2] == 'mesh':
        B, L, al, half = arcs.scene(a[1]); m = TR.mesh_of(B, half, *map(float, a[3:6]), 3); print(a[1], 'ne', m.ne, 'materials', m.GetMaterials()); b = B[0]
        print('volumes', [float(Integrate(CF(1) * dx(definedon=m.Materials(p[0])), m)) * (2 if half else 1) / b.vol[p[0]] - 1 for p in b.pieces], 'water+body', float(Integrate(1, m)) * (2 if half else 1) - 288); r = np.random.default_rng(1); bad = 0
        for _ in range(300):
            q = (r.random(3) * 2 - 1) * b.h * [.995, .99, .97]; q[1] = abs(q[1]) * (-1 if half else 1); x = b.at(*q); k = m(*x).nr; bad += k < 0 or not m[ElementId(VOL, k)].mat.startswith('sheet')
        print('places outside the solid', bad, 'of 300')
    else: TR.job(a[1], 'th', 3, *map(float, a[2:5]))
