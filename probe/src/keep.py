"""One carried lattice, walls out of reach: are the blocks that touch the body's functions the same after a move? python keep.py OUT.json"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time
import numpy as np
import quick
from lean import Box, Room, lengths
Mq = quick.use(); R = Room((0, 0, 0), (13, 13, 12)); out = {}
arg = dict(tensor=2, gs=2, inward=True, reach=3., n=4, layers=lengths(1., 200., 1., least=1 / 16), workers=4)
def mat(c, one):
    b = Box(c, (1., .8, .6)); m = Mq(R, b, 1.0, one=one, **arg)
    if one: m.arg["off"] = tuple(1 - (b.c - R.lo) % 1)
    S = quick.Space(R, b, **m.arg); t = time.time(); K, M, *_ = m.assemble(S); t = time.time() - t
    return S, (K + 200 * M).tocsr(), t, m.info["points"]
for one in (True, False):
    S, A, t, n = mat((6.3, 6.4, 6.2), one); S2, B, t2, n2 = mat((6.35, 6.43, 6.2), one)
    lo = S.start["b0_0"]; assert S.n == S2.n
    d = np.sqrt(np.maximum(A.diagonal(), 0)); top = d.max()
    P, Q = [Z[:lo][:, lo:S.nf] for Z in (A, B)], [Z[lo:, lo:] for Z in (A, B)]
    f = [Z[S.start["p"]:lo][:, S.start["p"]:lo] for Z in (A, B)]
    out[str(one)] = dict(cross=float(abs(P[0] - P[1]).max() / abs(P[0]).max()), own=float(abs(Q[0] - Q[1]).max() / abs(Q[0]).max()), film=float(abs(f[0] - f[1]).max() / abs(f[0]).max()), s=[t, t2], points=[n, n2])
    print(one, out[str(one)], flush=True)
json.dump(out, open(sys.argv[1], "w"))
