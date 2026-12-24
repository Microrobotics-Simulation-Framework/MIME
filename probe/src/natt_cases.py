"""NATT's cases for the squeeze of a film: the public cases file's own helpers, other numbers."""
import numpy as np, cases25 as C
CASES = {}
def cyl(g, R=6.): return dict(C._xy(letter="N"), box=C.box(-18, 18, 0, 24), bodies=[C.rigid(C.disc((0, R + g), R))])
def flat(g, a=4., t=1.): return dict(C._xy(letter="N"), box=C.box(-18, 18, 0, 24), bodies=[C.rigid(C.stadium(a, t, (0, t + g)))])
def get(cid):
    k, g = cid.split('@'); return dict(cyl=cyl, flat=flat)[k](float(g))
