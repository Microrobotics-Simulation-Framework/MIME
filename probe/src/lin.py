"""One linear solve of the frozen form, no time step and no carrying: K + beta M, body told to move, fluid at rest before (beta = density / time share).
python lin.py OUT.json BODY h=1,.8 beta=0,25 [n=3] [room=x,y,z] [c=x,y,z] [R=3]      BODY cube | ball | round (ball radius 1 in the middle of a round room of radius R)
The wall lengths follow the form's own rule for that beta. Prints the 6 x 6 resistance's diagonal and x-row."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp

import quick
import rule
import thrift
from lean import Ball, Box, Room, RoundRoom, least, lengths

thrift.warm(quick.Space)
out, kind = sys.argv[1:3]
a = dict(h="1", beta="0", n="3", room="5.6,3.8,3.8", c="2.8,1.9,1.9", R="3", workers="4", nang="60", rise="4", half="1,1,1", ridge="1e-13", ntet="0", L="", reach="1.5", off="0,0,0")
for z in sys.argv[3:]:
    k, v = z.split("=")
    assert k in a, k
    a[k] = v
fl = lambda k: [float(v) for v in a[k].split(",")]
rows = []
for h in fl("h"):
    betas = fl("beta")
    if kind == "round":
        R = float(a["R"])
        room, b = RoundRoom([R] * 3, R), Ball([R] * 3, 1.)
    else:
        room = Room([0., 0., 0.], fl("room"))
        b = Box(fl("c"), fl("half")) if kind == "cube" else Ball(fl("c"), 1.)
    n = int(a["n"])
    groups = {}
    for be in betas:
        groups.setdefault(lengths(1., be, h, least=least(b, h)) if not a["L"] else tuple(float(v) * h for v in a["L"].split(",") if v != "none"), []).append(be)
    for L, bs in groups.items():
        t0 = time.time()
        kw = dict(mu=1., rho=1., extra=0., fields="ap", ntet=int(a["ntet"]) or (n if room.round else max(2, n - 2)), n=n, reach=float(a["reach"]), off=tuple(fl("off")), gs=2, tensor=2, inward=True, rise=int(a["rise"]), ends=True, nang=int(a["nang"]), layers=L, sub=1, workers=int(a["workers"]), ridge=float(a["ridge"]))
        m = thrift.wrap(rule.March)(room, b, h, e=.25, follow="pull", order=4, **kw)
        new = quick.Space(room, b, **m.arg)
        K, M = m.assemble(new, None)[:2]
        nf, t1 = new.nf, time.time() - t0
        for be in bs:
            A = sp.csr_matrix(K + be * M)
            KR = A[:nf][:, nf:].toarray()
            KK = A[nf:][:, nf:].toarray()
            KK = KK + np.triu(KK, 1).T
            m.big = (K, M)
            Y = m.solve(new, A, -KR)
            S = KK + KR.T @ Y
            r = dict(h=h, beta=be, layers=L, S=S.tolist(), unknowns=int(m.info["unknowns"]), nnz=int(m.info["nnz"]), points=int(m.info["points"]), setup=t1, solve=m.info["t_solve"], mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
            rows.append(r)
            print("h %.4f beta %g lengths %s S %s | x-row %s | unk %d nnz %d pts %d set %.0f solve %.0f mem %.1f" % (h, be, np.round(L, 4), np.array2string(np.diag(S), precision=7), np.round(S[0], 5), r["unknowns"], r["nnz"], r["points"], t1, r["solve"], r["mem"]), flush=True)
            json.dump(dict(args=a, kind=kind, rows=rows), open(out, "w"))
        del K, M, m, new, A
