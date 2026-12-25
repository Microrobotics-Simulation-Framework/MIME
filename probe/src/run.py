"""run.py OUT MODE ARGS: counts, lists and points on one block of cells."""
import sys, json, time
import numpy as np
from cell3 import Scene, Block
from run3 import LIST, org, at, scaled, left, ranks


def out(d): print(json.dumps(d), flush=True); RES.append(d); json.dump(RES, open(sys.argv[1], 'w'))


RES = []; mode = sys.argv[2]; t0 = time.time()
if mode == 'count':          # place gap list: ranks with and without the gauge term, a planted copy
    p, gap, l = sys.argv[3], float(sys.argv[4]), sys.argv[5]; B = Block(Scene(gap), 1., org(p), at(p, gap), LIST[l], n=int(sys.argv[6]), beta=float(sys.argv[7]), eps=float(sys.argv[8]), gauge=1.); cen = B.cen; r = dict(mode=mode, cells=len(B.cells), place=p, gap=gap, list=l, np=B.np, cen_pts=B.pts[cen], ranks=ranks(B.K, B.m, cen), left=left(B.e0, B.K, B.b), e0=np.diag(B.e0).tolist())
    r['gauged'] = ranks(B.K + B.C, B.m, cen); r['left_gauged'] = left(B.e0, B.K + B.C, B.b)
    c = np.concatenate([np.arange(B.m), np.arange(3)]); c = np.concatenate([a * B.m + c for a in range(len(B.cells))]); r['copy'] = ranks(B.K[np.ix_(c, c)], B.m + 3, cen); r['t'] = time.time() - t0; out(r)
if mode == 'lists':
    p, gap = sys.argv[3], float(sys.argv[4]); B = Block(Scene(gap), 1., org(p), at(p, gap), LIST['S'], n=int(sys.argv[5]), beta=float(sys.argv[6]), eps=float(sys.argv[7])); out(dict(mode=mode, cells=len(B.cells), place=p, gap=gap, np=B.np, t=time.time() - t0, e0=np.diag(B.e0).tolist()))
    for l in LIST:
        k, a = B.pick(LIST[l]); out(dict(mode=mode, place=p, gap=gap, list=l, n=len(k) // 3, left=left(B.e0, B.K[np.ix_(a, a)], B.b[a])))
    for l in ('L30', 'I13', 'I22', 'L31'):        # gap factors in the two components along the wall only
        k, _ = B.pick(LIST[l]); f = [B.term[i % B.ns][0] == 0 or i < 2 * B.ns for i in k]; k = k[np.array(f)]; a = np.concatenate([c * B.m + k for c in range(len(B.cells))]); out(dict(mode=mode, place=p, gap=gap, list=l + '-two', n=len(k) / 3, left=left(B.e0, B.K[np.ix_(a, a)], B.b[a])))
    for l in ('L30', 'P10'):                      # ridge as a check of the digits
        k, a = B.pick(LIST[l]); out(dict(mode=mode, place=p, gap=gap, list=l + ' ridge 1e-12', n=len(k) // 3, left=left(B.e0, B.K[np.ix_(a, a)], B.b[a], 1e-12)))
if mode == 'pts':            # place gap list, then rules n:beta:eps
    p, gap, l = sys.argv[3], float(sys.argv[4]), sys.argv[5]
    for q in sys.argv[6:]:
        n, be, ep = q.split(':'); t = time.time()
        B = Block(Scene(gap), 1., org(p), at(p, gap), LIST[l], n=int(n), beta=float(be), eps=float(ep)); c = B.cen; A, _ = scaled(B.K)
        try: e = left(B.e0, B.K, B.b)
        except Exception as x: e = str(x)
        # points a cell: boxes shared by two, four, eight supports are counted by volume once (the unit cube of the lattice about the centre)
        cube = sum(w * np.prod([1 if (k - 2 * B.c0[d]) == 0 else .5 for d, k in enumerate(kk)]) for kk, _, _, w in B.kink if all(abs(k - 2 * B.c0[d]) <= 1 for d, k in enumerate(kk)))
        out(dict(mode=mode, place=p, gap=gap, list=l, rule=q, np=B.np, cube=cube, left=e, e0=np.diag(B.e0).tolist(), work=float(sum(3 * (k * B.m) ** 2 * w for _, k, _, w in B.kink)), t=time.time() - t))
if mode == 'wide':           # same region, other cells
    p, gap, n, be, ep = sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
    for q in sys.argv[8:]:
        l, w = q.split(':'); w = int(w); h = 1.75 / (w + .75); c = np.array(at(p, gap)) + (.11, .07, .09); B = Block(Scene(gap), h, c - h / 2 - w * h, c, LIST[l], w=(w,) * 3, n=n, beta=be, eps=ep); N = len(B.K); np_, e0, b, K, m = B.np, B.e0, B.b, B.K, B.m; del B; out(dict(mode=mode, place=p, gap=gap, list=l, w=w, h=h, cells=N // m, N=N, np=np_, m=m, left=left(e0, K, b, own=True), t=time.time() - t0)); del K
