"""rimrun.py OUT GAP LEVELS BETA [TOP] [SHIFT]: velocity-pressure solver on the moving plate over the floor of the room of 8, with cells refined near the edges only (any set of refined cells, graded two to one).
LEVELS: smallest cell 2^-LEVELS at the lower edges; a cell is halved while its distance to them is under BETA times its size. TOP: levels at the upper and upright edges. BETA < 0: nested cubes as before (check)."""
import os, sys
os.environ['BODY_R'] = '3.0'; os.environ['CUT'] = '1e-12'; os.environ['LEAN_TRIM'] = '1'
import json, time, resource, itertools
import numpy as np
import plrun, mine, disc, lean
from facemap import FaceMap
from disc import Leaf, G4


class Rim(plrun.Moving):
    def __init__(s, q, L, beta, top, regions=None):
        plrun.Moving.__init__(s, q.boxes, 0, [], lo=q.lo, hi=q.hi); s.mid = sum(s.boxes[0]) / 2; s.L = L; s.ref = [set() for _ in range(L + 1)]
        a, b = s.boxes[0]; E = [(np.array([p[0], p[1], p[2]]), u, lev) for u in range(3) for p, lev in s.edges(a, b, u, L, top)]
        if regions is not None:
            for k in range(1, L + 1):
                o, M = regions[k - 1]; s.ref[k - 1] = {tuple(int(o[d]) + J[d] for d in range(3)) for J in itertools.product(range(M), repeat=3)}
        else:
            C = set(itertools.product(range(s.n0), repeat=3))
            for k in range(L):
                h = s.hk(k); I = np.array(sorted(C), float).reshape(-1, 3); lo = s.org + h * I; hi = lo + h; hit = np.zeros(len(I), bool)
                for p, u, lev in E:
                    if k >= lev: continue
                    g = np.maximum(np.maximum(lo - p, p - hi), 0); g[:, u] = np.maximum(np.maximum(lo[:, u] - b[u], a[u] - hi[:, u]), 0); hit |= np.linalg.norm(g, axis=1) < beta * h
                if k < int(os.environ.get('ALL', '0')): hit[:] = True
                s.ref[k] = {tuple(int(v) for v in i) for i in I[hit]}; C = {(2 * i[0] + x, 2 * i[1] + y, 2 * i[2] + z) for i in s.ref[k] for x, y, z in itertools.product((0, 1), repeat=3)}
            for k in range(L - 1, 0, -1):
                for i in s.ref[k]:
                    for v in itertools.product((-1, 0, 1), repeat=3):
                        z = tuple(i[d] + v[d] for d in range(3))
                        if all(0 <= z[d] < s.n0 << k for d in range(3)): s.ref[k - 1].add(tuple(x >> 1 for x in z))

    def edges(s, a, b, u, L, top):
        v, w = [d for d in range(3) if d != u]
        for i, j in itertools.product((0, 1), repeat=2):
            p = np.zeros(3); p[v] = (a, b)[i][v]; p[w] = (a, b)[j][w]; low = u < 2 and p[2] == a[2]
            yield p, (L if low else min(L, top))

    def refd(s, k, I):
        if k < 0 or not all(0 <= I[d] < s.n0 << k for d in range(3)): return True
        return k < s.L and tuple(int(x) for x in I) in s.ref[k]

    def in_region(s, k, I):
        if not all(0 <= I[d] < (s.n0 << k if k >= 0 else s.n0 >> -k) for d in range(3)): return False
        return k <= 0 or tuple(int(x) >> 1 for x in I) in s.ref[k - 1]

    def refined(s, k, I): return k < s.L and tuple(I) in s.ref[k]


def find_leaves(self):
    r = self.rig; self.leaves, self.drywet = [], 0; g1 = G4[0]
    for k in range(r.L + 1):
        h = r.hk(k); C = itertools.product(range(r.n0), repeat=3) if k == 0 else sorted((2 * i[0] + x, 2 * i[1] + y, 2 * i[2] + z) for i in r.ref[k - 1] for x, y, z in itertools.product((0, 1), repeat=3))
        for I in C:
            if r.refined(k, I): continue
            x0 = r.org + h * np.array(I)
            if (x0 + h <= r.lo).any() or (x0 >= r.hi).any(): continue
            q = r.vol_quad(x0, h)
            if q is None or not q[1].sum() > 0: self.drywet += 1; continue
            lf = Leaf(); lf.k, lf.I, lf.x0, lf.h, lf.q, lf.vol = k, I, x0, h, q[:2], float(q[1].sum()); pn, px = q[0].min(0), q[0].max(0); e = (px - pn) * g1 / (1 - 2 * g1); lf.a = np.maximum(x0, pn - e); lf.l = np.minimum(x0 + h, px + e) - lf.a; lf.md = (((q[0] - x0) / h) * q[1][:, None]).sum(0) / lf.vol; self.leaves.append(lf)
    self.leafid = {(lf.k, lf.I): i for i, lf in enumerate(self.leaves)}


disc.Disc.find_leaves = find_leaves
KEPT = [0]                                                                 # bytes of every array kept for the loop
_call = lean.Pool.__call__


def counted(s, a): KEPT[0] += a.nbytes; return _call(s, a)


lean.Pool.__call__ = counted


def continuity(Y):
    """largest jump of any function across the faces between cells, at random points: the check on the edges and corners of the refined set"""
    g = np.random.default_rng(3); r = Y.rig; S = Y.sp; bad = 0.; n = 0
    for c in g.permutation(len(Y.leaves))[:600]:
        l = Y.leaves[c]
        for d, t in itertools.product(range(3), (0, 1)):
            z = [int(x) for x in l.I]; z[d] += 2 * t - 1; k = l.k; j = Y.leafid.get((k, tuple(z)))
            while k > 0 and j is None: k -= 1; z = [x >> 1 for x in z]; j = Y.leafid.get((k, tuple(z)))
            if j is None: continue
            m = Y.leaves[j]; X = np.maximum(l.a, m.a) + (np.minimum(l.a + l.l, m.a + m.l) - np.maximum(l.a, m.a)) * g.random((4, 3)); X[:, d] = l.x0[d] + t * l.h
            if (np.minimum(l.a + l.l, m.a + m.l) < np.maximum(l.a, m.a) - 1e-12).any(): continue
            A = {q: S.val(q, l.k, S.I[c], X) for q in S.incell[c]}; B = {q: S.val(q, m.k, S.I[j], X) for q in S.incell[j]}; n += 1
            for q in set(A) | set(B): bad = max(bad, float(abs(A.get(q, 0.) - B.get(q, 0.)).max()))
    return bad, n


if __name__ == '__main__':
    fn, g, L, beta = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); top = int(sys.argv[5]) if len(sys.argv) > 5 else L; t0 = time.time()
    q = mine.wallplate('th:W:%s:%d' % (g, L if beta < 0 else 0))
    if len(sys.argv) > 6: z = np.random.default_rng(int(sys.argv[6])).random(3) - .5; q.lo, q.hi, q.boxes = q.lo + z, q.hi + z, [(a + z, b + z) for a, b in q.boxes]
    dx = np.array([float(os.environ.get('DX', '0')), 0, 0]); q.boxes = [(a + dx, b + dx) for a, b in q.boxes]; base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; c0 = time.process_time()
    r = Rim(q, L, beta, top, list(zip([tuple(int(v) // 2 for v in o) for o in q.o[1:]], [n // 2 for n in q.n[1:]])) if beta < 0 else None)
    Y = lean.LDisc(r); Y.assemble(); c1 = time.process_time(); jump = continuity(Y) if 'DX' not in os.environ else 0.; c2 = time.process_time(); cnt = np.bincount([l.k for l in Y.leaves]).tolist(); print('leaves', Y.nl, cnt, 'jump', jump, flush=True); n = Y.n; nl = Y.nl
    P = lean.face_map(Y, FaceMap); d = P.fo.route(Y.net)[0], Y.gm; store = Y.store; S = lean.LSlots(Y); kept = KEPT[0]; c3 = time.process_time(); U, H, hit = lean.loop(S, Y, P, Y.load, d, 60, D0=Y.D0); c4 = time.process_time()
    o = dict(gap=float(g), L=L, beta=beta, top=top, leaves=nl, by_level=cnt, unknowns=n, jump=jump, kept=int(kept), R=np.asarray(H[-1]['E']).tolist(), steps=hit, ran=len(H) - 1, hist=[float(np.max(h['energy'])) for h in H], left={k: H[-1][k] for k in ('whole', 'rows', 'energy')}, NQ=os.environ.get('NQ', '4'), dx=float(dx[0]), base=base, cpu=dict(assembly=c1 - c0, solver=c3 - c2, set_up=c3 - c2 + c1 - c0, solve=c4 - c3), peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, t=time.time() - t0); json.dump(o, open(fn, 'w')); print({k: v for k, v in o.items() if k != 'R'}); print(np.round(np.diag(H[-1]['E']), 4))
