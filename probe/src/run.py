"""run.py OUT MODE ARGS: counts, lists and points on one block of cells."""
import sys, json, time
import numpy as np
from cell3 import Scene, Block
from run3 import LIST, org, at, scaled, left, ranks


def out(d): print(json.dumps(d), flush=True); RES.append(d); json.dump(RES, open(sys.argv[1], 'w'))


def two(l): return dict(deg=LIST[l][0], vec=LIST[l][1])


RES = []; mode = sys.argv[2]; t0 = time.time()
if mode == 'count':          # place gap list: ranks with and without the gauge term, a planted copy
    p, gap, l = sys.argv[3], float(sys.argv[4]), sys.argv[5]; B = Block(Scene(gap), 1., org(p), at(p, gap), **two(l), n=int(sys.argv[6]), beta=float(sys.argv[7]), eps=float(sys.argv[8]), gauge=1.); cen = B.cen; r = dict(mode=mode, cells=len(B.cells), place=p, gap=gap, list=l, np=B.np, cen_pts=B.pts[cen], ranks=ranks(B.K, B.m, cen), left=left(B.e0, B.K, B.b), e0=np.diag(B.e0).tolist())
    r['gauged'] = ranks(B.K + B.C, B.m, cen); r['left_gauged'] = left(B.e0, B.K + B.C, B.b)
    c = np.concatenate([np.arange(B.m), np.arange(3)]); c = np.concatenate([a * B.m + c for a in range(len(B.cells))]); r['copy'] = ranks(B.K[np.ix_(c, c)], B.m + 3, cen); r['t'] = time.time() - t0; out(r)
if mode == 'lists':
    p, gap = sys.argv[3], float(sys.argv[4]); B = Block(Scene(gap), 1., org(p), at(p, gap), **two('R'), n=int(sys.argv[5]), beta=float(sys.argv[6]), eps=float(sys.argv[7])); out(dict(mode=mode, cells=len(B.cells), place=p, gap=gap, np=B.np, t=time.time() - t0, e0=np.diag(B.e0).tolist()))
    for l in LIST:
        k, a = B.pick(*LIST[l]); out(dict(mode=mode, place=p, gap=gap, list=l, n=len(k), left=left(B.e0, B.K[np.ix_(a, a)], B.b[a])))
    for l in ('L30', 'Q50'):                      # ridge as a check of the digits
        k, a = B.pick(*LIST[l]); out(dict(mode=mode, place=p, gap=gap, list=l + ' ridge 1e-12', n=len(k), left=left(B.e0, B.K[np.ix_(a, a)], B.b[a], 1e-12)))
if mode == 'pts':            # place gap list, then rules n:beta:eps
    p, gap, l = sys.argv[3], float(sys.argv[4]), sys.argv[5]
    for q in sys.argv[6:]:
        n, be, ep = q.split(':')[:3]; t = time.time()
        B = Block(Scene(gap), 1., org(p), at(p, gap), **two(l), n=int(n), beta=float(be), eps=float(ep), thin=q.count(':') == 3); c = B.cen; A, _ = scaled(B.K)
        try: e = left(B.e0, B.K, B.b)
        except Exception as x: e = str(x)
        # points a cell: boxes shared by two, four, eight supports are counted by volume once (the unit cube of the lattice about the centre)
        cube = sum(w * np.prod([1 if (k - 2 * B.c0[d]) == 0 else .5 for d, k in enumerate(kk)]) for kk, _, _, w in B.kink if all(abs(k - 2 * B.c0[d]) <= 1 for d, k in enumerate(kk)))
        out(dict(mode=mode, place=p, gap=gap, list=l, rule=q, np=B.np, cube=cube, left=e, e0=np.diag(B.e0).tolist(), work=float(sum(3 * (k * B.m) ** 2 * w for _, k, _, w in B.kink)), t=time.time() - t))
if mode == 'wide':           # same region, other cells
    p, gap, n, be, ep = sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
    for q in sys.argv[8:]:
        l, w = q.split(':'); w = int(w); h = 1.75 / (w + .75); c = np.array(at(p, gap)) + (.11, .07, .09); B = Block(Scene(gap), h, c - h / 2 - w * h, c, **two(l), w=(w,) * 3, n=n, beta=be, eps=ep); N = len(B.K); np_, e0, b, K, m = B.np, B.e0, B.b, B.K, B.m; del B; out(dict(mode=mode, place=p, gap=gap, list=l, w=w, h=h, cells=N // m, N=N, np=np_, m=m, left=left(e0, K, b, own=True), t=time.time() - t0)); del K
if mode == 'mix':            # windows: list:c1:c2 (0:0 none); W32 = linear everywhere, quadratics and film scalar in the window
    p, gap = sys.argv[3], float(sys.argv[4]); w = tuple(map(int, sys.argv[5].split(',')))
    for q in sys.argv[6:]:
        l, a, b = q.split(':'); a, b = float(a), float(b); d = two(l) if l != 'W32' else dict(deg=LIST['Q32'][0] + (2,), vec=(3, -1))
        B = Block(Scene(gap), 1., org(p), at(p, gap), w=w, n=6, beta=3., eps=.3, win=(a, b) if b else None, **d); k = np.diag(B.K) > 0; nz = k.reshape(len(B.cells), -1).sum(1)
        out(dict(mode=mode, place=p, gap=gap, list=l, win=[a, b], cells=len(B.cells), unknowns=int(k.sum()), full=int((nz == B.m).sum()), left=left(B.e0, B.K, B.b, own=True) if k.all() else left(B.e0, B.K[np.ix_(k, k)], B.b[k]), points=B.np, t=time.time() - t0)); del B
