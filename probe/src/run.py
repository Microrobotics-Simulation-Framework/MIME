"""run.py OUT MODE ARGS: counts, lists, points and block solves on one block of cells."""
import sys, json, time, itertools
import numpy as np, scipy.linalg as sl
from cell3 import Scene, Block, EX

AT = dict(F=(4.13, 3.93), E=(5.07, 4.11), C=(5.07, 4.93), W=(8.12, 4.11), N=(8.12, 4.11)); ORG = (.37, .21, -.3)
o, x = 0, -1
LIST = {'S': (3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1), 'L54': (2,) + (1,) * 11 + (x, x), 'L30': (2, 1, 1, 1) + (o,) * 8 + (x, x), 'L21': (2,) + (o,) * 11 + (x, x), 'L15': (1,) + (o,) * 11 + (x, x),
        'P10': (2,) + (x,) * 13, 'P20': (3,) + (x,) * 13, 'I13': (2, x, x, x, o, x, x, x, x, x, x, x, o, o), 'I22': (2, x, x, x, 1, x, x, x, x, x, x, x, 1, 1), 'I19': (2, o, o, o, o, o, o, o, x, x, x, x, o, o),
        'noT': (2, 1, 1, 1, o, o, o, o, x, x, x, x, x, x), 'noz': (2, 1, 1, 1, x, x, x, x, o, o, o, o, x, x), 'G22': (2, 1, 1, 1) + (x,) * 10, 'L31': (2, 1, 1, 1, 1) + (x,) * 7 + (1, 1), 'L4': (1, o, o, o, o, x, x, x, x, x, x, x, o, o)}


def at(p, gap): return AT[p] + ({'F': gap / 2, 'E': gap / 2, 'C': gap / 2, 'W': .2, 'N': 4.2}[p],)


def scaled(K):
    d = 1 / np.sqrt(np.maximum(np.diag(K), 1e-300)); return K * d * d[:, None], d


def left(e0, K, b, rho=1e-10):
    A, d = scaled(K); A[np.diag_indices(len(d))] += rho; c = sl.cho_factor(A, lower=True, overwrite_a=True, check_finite=False); y = d[:, None] * b; return np.diag(e0 - y.T @ sl.cho_solve(c, y, check_finite=False)).tolist()


def ranks(K, m, cen):
    A, _ = scaled(K); w = np.linalg.eigvalsh(A); I = np.arange(cen * m, (cen + 1) * m); J = np.setdiff1d(np.arange(len(A)), I); c = np.linalg.eigvalsh(A[np.ix_(I, I)])
    B = A[np.ix_(J, J)]; B[np.diag_indices(len(J))] += 1e-13; S = A[np.ix_(I, I)] - A[np.ix_(I, J)] @ sl.cho_solve(sl.cho_factor(B, lower=True, check_finite=False), A[np.ix_(J, I)], check_finite=False)
    s = np.linalg.eigvalsh(S); f = lambda v: {('%g' % t): int((v > t * (w[-1] if v is w else c[-1])).sum()) for t in (1e-6, 1e-8, 1e-10, 1e-12, 1e-13)}
    return dict(block=f(w), alone=f(c), centre_given_rest=f(s), size=len(w), m=m, low=w[:12].tolist(), clow=c[:6].tolist(), slow=s[:6].tolist())


def out(d): print(json.dumps(d), flush=True); RES.append(d); json.dump(RES, open(sys.argv[1], 'w'))


RES = []; mode = sys.argv[2]; t0 = time.time()
if mode == 'count':          # place gap list: ranks with and without the gauge term, a planted copy
    p, gap, l = sys.argv[3], float(sys.argv[4]), sys.argv[5]; B = Block(Scene(gap), 1., ORG, at(p, gap), LIST[l], n=int(sys.argv[6]), beta=float(sys.argv[7]), eps=float(sys.argv[8]), gauge=1.); cen = len(B.cells) // 2; r = dict(mode=mode, place=p, gap=gap, list=l, np=B.np, cen_pts=B.pts[cen], ranks=ranks(B.K, B.m, cen), left=left(B.e0, B.K, B.b), e0=np.diag(B.e0).tolist())
    r['gauged'] = ranks(B.K + B.C, B.m, cen); r['left_gauged'] = left(B.e0, B.K + B.C, B.b)
    c = np.concatenate([np.arange(B.m), np.arange(3)]); c = np.concatenate([a * B.m + c for a in range(len(B.cells))]); r['copy'] = ranks(B.K[np.ix_(c, c)], B.m + 3, cen); r['t'] = time.time() - t0; out(r)
if mode == 'lists':
    p, gap = sys.argv[3], float(sys.argv[4]); B = Block(Scene(gap), 1., ORG, at(p, gap), LIST['S'], n=int(sys.argv[5]), beta=float(sys.argv[6]), eps=float(sys.argv[7])); out(dict(mode=mode, place=p, gap=gap, np=B.np, t=time.time() - t0, e0=np.diag(B.e0).tolist()))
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
        B = Block(Scene(gap), 1., ORG, at(p, gap), LIST[l], n=int(n), beta=float(be), eps=float(ep)); c = len(B.cells) // 2; A, _ = scaled(B.K)
        try: e = left(B.e0, B.K, B.b)
        except Exception as x: e = str(x)
        # points a cell: boxes shared by two, four, eight supports are counted by volume once (the unit cube of the lattice about the centre)
        cube = sum(w * np.prod([1 if (k - 2 * B.c0[d]) == 0 else .5 for d, k in enumerate(kk)]) for kk, _, _, w in B.kink if all(abs(k - 2 * B.c0[d]) <= 1 for d, k in enumerate(kk)))
        out(dict(mode=mode, place=p, gap=gap, list=l, rule=q, np=B.np, cube=cube, left=e, e0=np.diag(B.e0).tolist(), work=float(sum(3 * (k * B.m) ** 2 * w for _, k, _, w in B.kink)), t=time.time() - t))
if mode == 'wide':           # same region, other cells
    p, gap, n, be, ep = sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
    for q in sys.argv[8:]:
        l, w = q.split(':'); w = int(w); h = 1.75 / (w + .75); c = np.array(at(p, gap)) + (.11, .07, .09); B = Block(Scene(gap), h, c - h / 2 - w * h, c, LIST[l], w=(w,) * 3, n=n, beta=be, eps=ep); N = len(B.K); np_, e0, b, K, m = B.np, B.e0, B.b, B.K, B.m; del B; out(dict(mode=mode, place=p, gap=gap, list=l, w=w, h=h, N=N, np=np_, m=m, left=left(e0, K, b), t=time.time() - t0)); del K
