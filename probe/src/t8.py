"""The poses with the smallest pieces, h = 1: the least pivot of the rows, how dependent a patch's functions are once each has unit strain norm, and whether a repeated patch visit helps.
python t8.py OUT off0,off1,off2 d0,d1,d2 | python t8.py OUT pose INDEX"""
import numpy as np, time, sys, json, fb, poses
from solve import cg
if sys.argv[2] == 'pose': O, Dd = poses.poses(); off, d = O[int(sys.argv[3])], Dd[int(sys.argv[3])]
else: off = np.array([float(v) for v in sys.argv[2].split(',')]); d = np.array([float(v) for v in sys.argv[3].split(',')])
res = {}; S = fb.Rig(3, 7, 0, off, d, 1., [], [1.], 100.); pv = S.piv; i = np.argmin(pv[:, 0]); j = np.argmin(pv[:, 1] / pv[:, 2]); k = np.argmin(pv[:, 1] / np.sqrt(pv[:, 0]))
def save(): json.dump(res, open(sys.argv[1], 'w'), indent=0)
res.update(pieces=len(pv), smallest_volume=float(pv[i, 0]), its_rms_half_widths=[float(pv[i, 1] / np.sqrt(pv[i, 0])), float(pv[i, 2] / np.sqrt(pv[i, 0]))], least_thin_over_long=float(pv[j, 1] / pv[j, 2]), least_rms_half_thickness=float(pv[k, 1] / np.sqrt(pv[k, 0])), zero_axes=int((pv[:, 1] == 0).sum())); print(res, flush=True); save()
S.metric(); res['least_row_metric_pivot2'] = S.sch_low; Dc = S.Dh; cn = np.sqrt(S.diag)
for kind in ('cell', 'star'):
    pl, keys = fb.lat_patches(kind, S.n[0], 0, S.inv); sm = []
    for p in pl:
        lo = Dc.indptr[p]; hi = Dc.indptr[p + 1]; ii = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]); rows, rl = np.unique(Dc.indices[ii], return_inverse=True)
        A = np.zeros((max(len(rows), len(p)), len(p))); A[rl, np.repeat(np.arange(len(p)), hi - lo)] = Dc.data[ii]; R = np.linalg.qr(A / cn[p], mode='r'); sv = np.linalg.svd(R, compute_uv=False); sm.append(sv[-1] / sv[0])
    sm = np.array(sm); res[kind] = dict(patches=len(sm), least_scaled_singular=float(sm.min()), below_1e=[int((sm < t).sum()) for t in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16)]); print(kind, res[kind], flush=True); save()
rhs = S.rhs(); nk = S.Dh.shape[0] - S.nrow; xi = np.zeros(S.Dh.shape[0]); xi[:nk] = np.random.default_rng(5).standard_normal(nk); br = S.Dht @ xi; S.setup('cell+star'); res['patch_pivot_min'] = S.pmin
for rep in (1, 2):
    fb.SLevel.rep = rep; q = res['rep%d' % rep] = {}
    for nm, b in (('load', rhs[0]), ('rnd', br)):
        try: x, it, kap, hist = cg(S.H, S.cycle, b, maxit=60); q['cg_' + nm] = dict(it=it, kappa=float(kap), last=float(hist[-1]), true=float(np.linalg.norm(b - S.H(x)) / np.linalg.norm(b)))
        except Exception as e: q['cg_' + nm] = 'failed: ' + type(e).__name__
        print(rep, nm, q['cg_' + nm], flush=True); save()
    try: x, it, hist, tr = S.saddle(S.cycle, rhs, 100); F = S.drag(x[0]); q['sad_load'] = dict(it=it, err_pct=100 * (F / 270.31270324751506 - 1), trueres=tr, last=float(hist[-1]))
    except Exception as e: q['sad_load'] = 'failed: ' + type(e).__name__
    print(rep, q['sad_load'], flush=True); save()
