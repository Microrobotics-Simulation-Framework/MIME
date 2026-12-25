"""drv2.py KIND EPS OUT [plant]: one pose, tiny piece's geometry against the reference, drag by the direct solve."""
import sys, json, time
import numpy as np
from geom import Rig
from disc import Disc
from levels import leaf_level
from loop import Sys, direct
import pose3
kind, eps, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]; plant = float(sys.argv[4]) if len(sys.argv) > 4 else 0.
off, d, info = pose3.make(kind, eps); t0 = time.time()
rig = Rig(off, d, info.get('ecc', pose3.ECC), 1.0, 3, 3.0); dc = Disc(rig); pt = pose3.probe(kind, info)
rec = dict(kind=kind, target=eps, eps=info['eps'], off=off.tolist(), d=d.tolist(), pieces=len(dc.leaves), cells_without_points=dc.drywet, plant=plant)
rec['smallest'] = min(l.vol / l.h ** 3 for l in dc.leaves)
tl = [l for l in dc.leaves if (l.x0 <= pt).all() and (pt <= l.x0 + l.h).all()]
rf = pose3.ref(kind, off, d); rec['ref'] = rf
if tl:
    l = tl[0]
    if plant: l.q = (l.q[0], l.q[1] * (1 + plant * np.random.default_rng(1).uniform(-.5, .5, len(l.q[1])))); l.vol = float(l.q[1].sum())
    rec['leaf'] = dict(level=l.k, vol=l.vol, share=l.vol / l.h ** 3, points=len(l.q[1]), box=l.l.tolist())
    if kind != 'cc' and kind != 'be':
        v = np.array(info['v'], float); fa = []
        for ax in range(3):
            x0 = l.x0.copy(); x0[ax] = v[ax]; fa.append(float(rig.face_quad(x0, l.h, ax)[0][1].sum()))
        rec['leaf']['faces'] = fa
    if kind == 'cc':
        x0 = l.x0.copy(); rec['leaf']['faces'] = [float(rig.face_quad(x0, l.h, 2)[0][1].sum())]
else: rec['leaf'] = None
json.dump(rec, open(out, 'w'), indent=1); print(rec, flush=True)
dc.assemble()
class SV: pass
sv = SV(); sv.dc = dc; sv.lv = [leaf_level(dc)]; S = Sys(sv)
Ud, pd, inf = direct(S, dc.F, dc.G, print)
DU = S.l.Dx(Ud); c = dc.F.T @ Ud; Ed = dc.D0 - c - c.T + DU.T @ DU; Ds = 0.5 * (Ed + Ed.T); Rd = dc.D0 - dc.F.T @ Ud - dc.G.T @ pd
rec['normal'] = float(d @ Ds[:3, :3] @ d)
rec.update(unknowns=dc.n, drag=Ds.tolist(), reaction_against_energy=float(np.linalg.norm(Rd - Ds) / np.linalg.norm(Ds)), direct={k: v for k, v in inf.items() if isinstance(v, (int, float, str, list))}, lift_energy=dc.D0.tolist(), seconds=time.time() - t0)
json.dump(rec, open(out, 'w'), indent=1); print('drag trace', np.trace(Ds), 'react', rec['reaction_against_energy'], inf, flush=True)
