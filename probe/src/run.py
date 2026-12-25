"""run.py OUT SHAPE GAP H LIST N:BETA:EPS LATTICE STEPS [WINDOW or 0] [WEIGHT s or d] [BITS]: resistance of six motions, steps, speeds, points, bytes."""
import sys, json, time, resource
import numpy as np
import form
from scenes import Plate, Ball, Holed, ORG
from ref import points
fn, shape, g, h, lst, q, lat, most = sys.argv[1:9]; win = tuple(map(float, sys.argv[9].split(':'))) if len(sys.argv) > 9 and sys.argv[9] != '0' else None; wt = sys.argv[10] if len(sys.argv) > 10 else 's'; g, h = float(g), float(h); n, be, ep = q.split(':'); peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
base = peak(); org = (ORG if lat == '0' else np.random.default_rng(int(lat)).random(3)) * h - h; sc = Holed(g, float(shape[1:])) if shape[0] == 'H' else (Plate if shape == 'plate' else Ball)(g); bits = int(sys.argv[11]) if len(sys.argv) > 11 else 32; R = form.Room(sc, h, org, lst, int(n), float(be), float(ep), win=win, wt=wt); o = dict(shape=shape, gap=g, h=h, list=lst, rule=q, lattice=lat, window=win, bits=bits, weight=wt, active=int((np.einsum('iaa->ia', R.lv0.K[:, 0]) > 0).sum()), cells=len(R.lv0.cells), unknowns=len(R.lv0.cells) * R.m, points=R.np, points_a_cell=R.np / len(R.lv0.cells), points_worst=float(R.pts.max()), volume=float(R.vol), t_asm=R.t_asm, base=base, peak_asm=peak())
R.levels(bits); o.update(store=R.store(), peak_set=peak(), levels=[len(v.cells) for v in R.lv], e0=np.diag(R.e0).tolist()); F = R.solve(int(most)); o.update(R=F.tolist(), steps=R.steps, tail=R.hist.tolist(), last=R.res, residual=R.true, peak=peak(), t_solve=R.t_solve); json.dump(o, open(fn, 'w')); print(np.diag(F), o['peak'], flush=True)
P = points('plate', g); o['speed'] = R.speed(P, R.coef(R.T0)).tolist(); json.dump(o, open(fn, 'w'))
