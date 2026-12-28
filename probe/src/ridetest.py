"""riding points against cut points: six resistances. python ridetest.py OUT.json al WHAT poses   WHAT: ride | cut (35-point tetrahedra) | frozen (64) | ride2 (2 points) | fresh (ride, nothing kept)"""
import json
import os
import resource
import sys
import time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

import build
import lean
import quick
import ride
from lean import Box, Room, least, lengths, rot

out, al, what, poses = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4])
size, half = float(sys.argv[5]) if len(sys.argv) > 5 else 14., int(sys.argv[6]) if len(sys.argv) > 6 else 3
h = 1.0
if what[-3:] == "few":                                         # the layers without their three copies times the normal
    lean.Space.lay = 1
    what = what[:-3]
way = sys.argv[7] if len(sys.argv) > 7 else "direct"
room = Room((0, 0, 0), (size,) * 3 if size else (8, 6, 6))
mid = np.full(3, size / 2) + (-.1, .07, -.03) if size else np.array((4.2, 3.07, 2.9))
keep, rows = {}, []
import numba
numba.set_num_threads(1)
for p in range(poses):
    b = Box(mid + .1 * p * np.array((.8, .5, .33)), (1., .8, .6), rot((1, 2, 3), np.radians(35)))
    m = quick.March(room, b, h, n=4, ntet=64 if what == "frozen" else 35, reach=1.5, gs=2, inward=True, layers=lengths(1.0, al, h, least=least(b, h)))
    if what == "frozen":
        m.ntet = 4
    if what == "cut5":
        m.ntet = 5
    S = quick.Space(room, b, **m.arg)
    lean.Space = quick.Space
    t = time.time()
    if what[:4] == "ride" or what == "fresh":
        if what == "fresh":
            keep = {}
        K, M = ride.assemble(m, S, np.full(3, half), keep, few=2 if what == "ride2" else 6 if what == "ride6" else None)
        note = keep["t"]
    else:
        if what[:3] == "cut":
            def pts(new, old):
                for c, X, w, i, f in build.points(m, S):
                    if f:
                        X, w = X()
                        i = np.zeros(len(X), bool)
                    yield c, X, w, i, False
            m.points = pts
        K, M = lean.March.assemble(m, S)[:2]
        note = {k: float(m.info[k]) for k in ("points", "volume", "volume_body")}
    t1 = time.time() - t
    A = K + al * M
    nf = S.nf
    KR = A[:nf][:, nf:].toarray()
    KK = A[nf:][:, nf:].toarray()
    KK = KK + np.triu(KK, 1).T
    import solver
    solver.threads(4)
    m.nthread = 4
    m.solver, m.tol, m.Vn = way, 1e-8, np.ones(6)
    if way == "fast":                                           # one load more, first: a push of 1, as in a march
        m.how = dict(ridge=1e-9)
        Y = quick.March.solve(m, S, A.tocsr(), np.concatenate([-KR[:, :1], -KR], 1))[:, 1:]
        print("   solver", {k: m.info.get(k) for k in ("steps", "t_full", "t_make", "t_fast", "patch_GB", "patches", "kinds", "coarse")}, flush=True)
    else:
        Y = quick.March.solve(m, S, A.tocsr(), -KR)
    solver.threads(1)
    note['tail'] = time.time() - t - t1
    R = KK + KR.T @ Y
    rows.append(dict(what=what, al=al, pose=p, R=R.tolist(), build=t1, note={k: float(v) for k, v in note.items()}, unknowns=m.info["unknowns"], nnz=m.info["nnz"], solve=m.info.get("t_solve"), mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
    print(what, al, "pose", p, np.round(np.diag(R), 5), "build %.1f" % t1, {k: round(float(v), 3) for k, v in note.items()}, "unknowns", m.info["unknowns"], "nnz %.1f M solve %.0f mem %.1f" % (m.info["nnz"] / 1e6, m.info.get("t_solve", 0), rows[-1]["mem"]), flush=True)
    json.dump(rows, open(out, "w"))
