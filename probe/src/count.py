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
        if ph in (33, 13): n = 1 if np.ndim(b) == 1 else b.shape[1]; w = (4 if k == 'sym' else 2)*getattr(s, '_fill', 0); t = int(s.iparm[6]); solved(k, A.shape[0], A.nnz, 0, 0., n*(w+t*(w+(4 if k == 'sym' else 2)*A.nnz)), n, 0)
        return r
    P._call_pardiso = call
def take():
    """what was done since the last take: {'sums': {kind: [visits, points, operations]}, 'solves': [[kind, rows, factors, right sides, entries, fill, factor operations, solve operations]]}, work = operations of sums (not 'check') + solves"""
    o = dict(sums={k: list(v) for k, v in S.items()}, solves=[[k[0], k[1], v[0], v[1], v[2], v[3], v[4], v[5]] for k, v in V.items()]); o['ops_sums'] = sum(v[2] for k, v in S.items() if k != 'check'); o['ops_solves'] = sum(v[4]+v[5] for v in V.values()); o['work'] = o['ops_sums']+o['ops_solves']; S.clear(); V.clear(); return o
