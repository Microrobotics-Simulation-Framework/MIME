"""count.py (R11RAC): counts the work of every step: visits and points by kind, every sparse solve. The same file in every program of the race.
install(fo, st, so): hooks Form.sums, Form.weakm (bent grids), Matter.speeds and every MKL Pardiso call; the numbers of the run don't change.
A program that sums in its own way (not through Form.sums) calls visit() itself; a solve that isn't Pardiso's calls solved().
A point's price = (BASE, or RATE with the speeds of the grids) + PROD x matrices made in the visit. Fixed for every scene (means over four scenes of R10SPD's count of the kernel's own text)."""
import time, collections, numpy as np
BASE, RATE, PROD = 4900., 6500., 2600.
S = collections.defaultdict(lambda: [0, 0, 0.]); V = collections.defaultdict(lambda: [0, 0, 0, 0, 0., 0., 0])
NAME = {1: 'mass', 2: 'loss', 3: 'mass+loss', 4: 'carrying', 5: 'mass+carrying', 6: 'loss+carrying', 7: 'mass+loss+carrying', 8: 'check'}
def visit(kind, points, matrices, rates=False):
    """one pass over `points` points that makes `matrices` matrices (or the same work as that many), with the grids' speeds or without"""
    z = S[kind]; z[0] += 1; z[1] += int(points); z[2] += points*((RATE if rates else BASE)+PROD*matrices)
def solved(kind, n, entries, fill, factor_ops, solve_ops, rhs=1, factors=1):
    """kind: 'sym' or 'unsym'. entries of the matrix, filled entries of its factor, operations of factor and of all solves"""
    z = V[kind, int(n)]; z[0] += factors; z[1] += rhs; z[2] = max(z[2], int(entries)); z[3] = max(z[3], int(fill)); z[4] += factor_ops; z[5] += solve_ops; z[6] += 1
def install(fo, st, so=None):
    f = fo.Form.sums
    def sums(s, c, pc, want, *a, **k): want != 8 and visit(NAME[want], len(pc[0]), bin(want & 7).count('1'), bool(want & 4)) or want == 8 and visit('check', len(pc[0]), 0); return f(s, c, pc, want, *a, **k)
    fo.Form.sums = sums; g = fo.Form.weakm
    def weakm(s, c):
        for b in np.flatnonzero(s.own): visit('weak law, bent grid', 25*len(c['Vl'][b]), 2)                                  # R13 is summed again where a grid bends
        return g(s, c)
    fo.Form.weakm = weakm
    if so is not None:
        h = so.Matter.speeds
        def speeds(s, *a, **k): visit('matter', 3*len(s.T), 1); return h(s, *a, **k)
        so.Matter.speeds = speeds
    P = st.PyPardisoSolver; old = P._call_pardiso
    def call(s, A, b):
        k = 'sym' if s.mtype in (2, -2, 1) else 'unsym'; ph = s.phase
        if ph in (11, 12, 13): s.iparm[17] = s.iparm[18] = -1
        r = old(s, A, b)
        if ph in (11, 12, 13): s._fill = int(s.iparm[17]); solved(k, A.shape[0], A.nnz, s._fill, 1e6*int(s.iparm[18]), 0., 0)
        if ph in (33, 13):
            n = 1 if np.ndim(b) == 1 else b.shape[1]; w = (4 if k == 'sym' else 2)*getattr(s, '_fill', 0); t = int(s.iparm[6]); solved(k, A.shape[0], A.nnz, 0, 0., n*(w+t*(w+(4 if k == 'sym' else 2)*A.nnz)), n, 0); r = settle(P, old, s, A, b, r, k)
        return r
    P._call_pardiso = call
LEFT = {}; LOUD = []; LINE = 1e-9
def leftover(s, A, b, x):
    """b - A x; its size over the load's, the worst column; the same over |A| |x| + |b| (rounding of the leftover itself: about 1e-16)"""
    b = np.asarray(b, float).reshape(len(b), -1, order='F'); x = np.asarray(x, float).reshape(len(b), -1, order='F'); mul = (lambda M, v: M@v+M.T@v-M.diagonal()[:, None]*v) if s.mtype in (2, -2, 1) else (lambda M, v: M@v); r = b-mul(A, x); nb = np.linalg.norm(b, axis=0); k = nb > 0
    if not k.any(): return r, 0., 0.
    e = np.linalg.norm(r, axis=0)[k]/nb[k]; f = np.linalg.norm(r, axis=0)[k]/np.linalg.norm(mul(abs(A), abs(x))+abs(b), axis=0)[k]; return r, float(e.max()) if np.isfinite(e).all() else np.inf, float(f.max()) if np.isfinite(f).all() else np.inf
def settle(P, old, s, A, b, x, kind):
    """gap 13 of PACK.md: nothing is touched at or under 1e-9"""
    r, e, f = leftover(s, A, b, x); z = LEFT.setdefault(kind, [0, 0., 0., 0., 0, 0, 0]); z[0] += 1; z[1] = max(z[1], e); e0 = e
    def rounds(q, x, r, e, f):
        for _ in range(5):
            if e <= 1e-12: break
            y = x+np.asarray(old(q, A, np.asfortranarray(r.reshape(np.shape(b), order='F')))).reshape(np.shape(x), order='F'); r1, e1, f1 = leftover(s, A, b, y)
            if not e1 < .5*e: break
            x, r, e, f = y, r1, e1, f1
        return x, r, e, f
    if not e <= LINE:
        z[4] += 1; s.phase = 33
        if np.isfinite(e): x, r, e, f = rounds(s, x, r, e, f)
        if not e <= LINE:
            z[5] += 1; q = P(mtype=s.mtype); q.iparm[0] = 1; q.iparm[1] = 0; q.iparm[7] = 2; q.iparm[9] = 13 if kind == 'unsym' else 8; q.iparm[10] = q.iparm[12] = 1 if kind == 'unsym' else 0; q.phase = 12; old(q, A, np.zeros((A.shape[0], 1), order='F')); q.phase = 33; y = np.asarray(old(q, A, np.asfortranarray(b))).reshape(np.shape(x), order='F'); r1, e1, f1 = leftover(s, A, b, y); y, r1, e1, f1 = rounds(q, y, r1, e1, f1); q.phase = -1; q.free_memory(everything=True)
            if e1 < e or not np.isfinite(e): x, e, f = y, e1, f1
        bad = not e <= LINE; z[6] += bad; LOUD.append('LEFTOVER%s %s solve of %d: %.1e at first, %.1e left (%.1e of |A||x|)' % (' FAILED' if bad else '', kind, A.shape[0], e0, e, f))
    z[2] = max(z[2], e); z[3] = max(z[3], f); return x
def take():
    """what was done since the last take: {'sums': {kind: [visits, points, operations]}, 'solves': [[kind, rows, factors, right sides, entries, fill, factor operations, solve operations]]}, work = operations of sums (not 'check') + solves. left: {kind: [solves, worst leftover at first, at last, last over |A||x|, repeated, factored again, failed]}"""
    o = dict(sums={k: list(v) for k, v in S.items()}, solves=[[k[0], k[1], v[0], v[1], v[2], v[3], v[4], v[5]] for k, v in V.items()]); o['ops_sums'] = sum(v[2] for k, v in S.items() if k != 'check'); o['ops_solves'] = sum(v[4]+v[5] for v in V.values()); o['work'] = o['ops_sums']+o['ops_solves']; o['left'] = {k: list(v) for k, v in LEFT.items()}; o['loud'] = list(LOUD); S.clear(); V.clear(); LEFT.clear(); LOUD.clear(); return o
