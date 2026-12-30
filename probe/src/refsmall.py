"""refsmall.py: ref3.py with every size at the body scaled by the body (ref3's sizes are for bodies of about one unit). python refsmall.py scenes3/NAME.json [...] q=1.3/.9"""
import sys, os, numpy as np, ref3
from netgen.occ import *
from ngsolve import Mesh
def mesh(S, q, k):
    b = S.bodies[0]; l = b.R if b.shape == 'ball' else min(b.half)/.6; room = Box((0, 0, 0), tuple(S.room)); room.faces.name = 'wall'; hf, he = .3*q*l, .1*q*l
    if b.shape == 'ball': g = Sphere(Pnt(*b.c), b.R)
    else: a = np.arccos(np.clip((np.trace(b.Q)-1)/2, -1, 1)); n = np.array([b.Q[2, 1]-b.Q[1, 2], b.Q[0, 2]-b.Q[2, 0], b.Q[1, 0]-b.Q[0, 1]]); g = Box(tuple(b.c-b.half), tuple(b.c+b.half)).Rotate(Axis(tuple(b.c), gp_Dir(*map(float, n))), np.degrees(a))
    g.faces.name = 'skin'
    for f in g.faces: f.maxh = hf
    if b.shape != 'ball':
        for e in g.edges: e.maxh = he
    m = Mesh(OCCGeometry(room-g).GenerateMesh(maxh=1.3*q, grading=.3)); m.Curve(k); return m
ref3.mesh = mesh
a = sys.argv[1:]; Q = [v for v in a if v[:2] == 'q='][0][2:].split('/')
for p in [v for v in a if v.endswith('.json')]:
    for q in Q:
        try: ref3.one(p, dict(q=q))
        except Exception as e: import traceback; traceback.print_exc(); print('failed', p, q)
