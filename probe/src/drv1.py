"""drv1.py KIND EPS OUT: one pose, tiny piece's volume against the reference, drag by the direct solve."""
import sys, json, time
import numpy as np
import pose3, poses
kind, eps, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
off, d, info = pose3.make(kind, eps); t0 = time.time()
poses.poses = lambda n=16, seed=0: (np.array([off]), np.array([d]))
import refs
refs.drag = lambda *a, **k: float('nan')
import sysb, mot, direct
ecc = info.get('ecc', pose3.ECC); Y = sysb.Sys(0, 3, 3.0, 1.0, ecc, w='box:parts:block', mgon=False); S, Lf = Y.S, Y.Lf; pt = pose3.probe(kind, info)
assert (S.C[0] == off + ecc * d).all()
lv = np.array([k for k, x in S.leaf]); hh = S.h0 / 2.0 ** lv; x0 = S.org + hh[:, None] * np.array([x for k, x in S.leaf]); vol = S.piv[:, 0]
rec = dict(kind=kind, target=eps, eps=info['eps'], off=off.tolist(), d=d.tolist(), pieces=len(S.leaf), smallest=float((vol / hh ** 3).min()))
i = np.flatnonzero((x0 <= pt).all(1) & (pt <= x0 + hh[:, None]).all(1)); rec['ref'] = pose3.ref(kind, off, d)
rec['leaf'] = dict(level=int(lv[i[0]]), vol=float(vol[i[0]]), share=float(vol[i[0]] / hh[i[0]] ** 3)) if len(i) else None
json.dump(rec, open(out, 'w'), indent=1); print(rec, flush=True)
F, G, D0, net = mot.six(S, Lf); (Us, Ps), inf = direct.lu(S, Lf, F, G)
V = Lf.D[:Lf.nk] @ Us; Ds = D0 - F.T @ Us - Us.T @ F + V.T @ V; Ds = 0.5 * (Ds + Ds.T); R = D0 - F.T @ Us - G.T @ Ps
rec['normal'] = float(d @ Ds[:3, :3] @ d)
rec.update(unknowns=int(Lf.n), drag=Ds.tolist(), reaction=R.tolist(), reaction_against_energy=float(np.linalg.norm(R - Ds) / np.linalg.norm(Ds)), direct=inf, lift_energy=D0.tolist(), seconds=time.time() - t0)
json.dump(rec, open(out, 'w'), indent=1); print('drag trace', np.trace(Ds), 'react', rec['reaction_against_energy'], inf, flush=True)
