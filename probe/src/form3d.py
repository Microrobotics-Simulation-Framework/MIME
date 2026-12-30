"""form3d.py: the repaired points, but the functions left out that the old program lost as "not a number"."""
import numpy as np, time, gc; import form3j, form3w
from form3w import *
def lost(S, cell, lift):
    f = form3j.build(form3j.Form(S, cell, lift)); has = np.diff(f.ptr) > 0; dg = np.zeros((f.nn, 3)); dg[has] = np.stack([f.V[f.ptr[:-1][has], a, a] for a in range(3)], 1); return np.isnan(dg)
def solve(S, cell=1., lift=1., **k):
    t0 = time.time(); b = lost(S, cell, lift); gc.collect(); f = form3w.build(form3w.Form(S, cell, lift)); t1 = time.time(); print('  thrown out: %d unknowns; by body' % b.sum(), [int(b[f.of[i]:f.of[i+1]].sum()) for i in range(len(f.b))], 'room', int(b[:f.nr].sum()), flush=True)
    j = np.flatnonzero(np.diff(f.ptr) > 0); f.V[f.ptr[j][:, None], np.arange(3), np.arange(3)] = np.where(b[j], np.nan, f.V[f.ptr[j][:, None], np.arange(3), np.arange(3)]); form3w.solve_form(f)
    return dict(P=f.Pw, n=f.nsolve, pts=f.pts, steps=f.steps, stored=f.stored, t_setup=round(t1-t0, 1), t_solve=round(time.time()-t1, 1), warn=[])
