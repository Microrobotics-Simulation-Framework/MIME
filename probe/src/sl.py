"""value and slope of one number of a scene in two codes, one place at a time. form P, Z (points rule with a fixed margin at a tie), F (as it was, no margin); words after a plus change one thing in P"""
import sys, os, json, time, traceback, numpy as np
FORM = sys.argv[2] if __name__ == '__main__' and len(sys.argv) > 2 else os.environ.get('FORM', 'P')
if FORM[0] == 'M': sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mend')); import zpot_space as _z; _z.OPT.update(way=int(FORM[1]), mid=int(FORM[2]))        # M, way of strips, places from the middle
import scn, iface, scipy.sparse as sp
D0 = 1e-6
def value(R, goal):
    """number, and the speeds whose power it is"""
    m, v = goal
    if m == 'drag': return float(v@R[:3, :3]@v), v, 1.
    w = np.linalg.solve(R[:3, :3], v); return float(v@w), w, -1.
class P:
    knob = {}
    def __init__(s, sc, h, off, rat=None):
        import present, pr; global present_
        s.rat = rat; p = present
        if rat is not None:
            R0 = p.Ratio
            class Mix:
                def __init__(q, B, h1, h2): q.own = R0(B, h1, h2)
                def __call__(q, X, H): return rat(X, H)
                def corners(q): return q.own.corners()
                def look(q, X, H): return q.own.look(X, H)
            p.Ratio = Mix
            try: s.S = p.space(sc, np.zeros((1, 3)), h, off)
            finally: p.Ratio = R0
        else: s.S = p.space(sc, np.zeros((1, 3)), h, off)
        S = s.S; s.key = (S.N, S.B.shape[0], S.npc, len(S.tree.L)); s.np = len(S.W)
    def solve(s, goal): S = s.S; s.J, v, s.sg = value(S.resist(), goal); s.u = S.u[:, :3]@v; s.p = S.p[:, :3]@v; return s
    def en(s, o): S = s.S; return float(o.u@(S.A@o.u)+2*o.p@(S.B@o.u)-o.p@(S.C@o.p))
    def parts(s, o):
        """the same number in four parts: strain, pressure times volume, added stiffness (own functions, joins, part-strength cells), added give of rows"""
        S = s.S; n = S.ns; u = o.u; v = 0.
        for lo in range(0, len(S.W), 150000):
            q = slice(lo, lo+150000); F, L, dL = S.funcs(S.X[q], S.a[q], S.pc[q]); U = u[2*n:]; a, b, c, d = F[1]@u[:n]+dL[:, 0]@U, F[2]@u[:n]+dL[:, 1]@U, F[1]@u[n:2*n]+dL[:, 2]@U, F[2]@u[n:2*n]+dL[:, 3]@U; v += float(S.W[q]@(2*a*a+2*d*d+(b+c)**2))
        return [v, float(2*o.p@(S.B@u)), float(u@(S.A@u))-v, -float(o.p@(S.C@o.p))]
    def same(s, o): return s.key == o.key
    def count(s, full):
        import present; c = present.count(s.S, full=full); return {k: c.get(k) for k in ('unknowns', 'matrix', 'fill', 'cells', 'points', 'hmin')}
class Z:
    knob = {}
    def __init__(s, sc, h, off, rat=None): import zpot_space as pot; s.sp = pot.Space(sc, pot.bits(sc)[0], iface.placed(sc, np.zeros((1, 3))), h, off); s.key = frozenset(s.sp.cell); s.np = s.sp.np; s.pot = pot
    def solve(s, goal):
        A = s.A = s.sp.level(); ne = s.sp.G.Qz.shape[0] if hasattr(s.sp.G, 'Qz') else 0; U = np.vstack([np.eye(3), np.zeros((0, 3))]); X = s.pot.direct(A, U); n = A.nc*A.nt
        R = sum((lambda f: f.T@f)(a@X[ix]+T@U) for a, T, ix in zip(A.R, A.T, A.ix)); s.J, v, s.sg = value(R, goal); x = X@v; s.raw = np.einsum('zij,zj->zi', A.B, x[:n].reshape(A.nc, -1)); s.num = x[n:]/A.dz; s.v = v; s.ix = {c: k for k, c in enumerate(s.sp.cell)}; return s
    def en(s, o): c = s.sp.cell; return float(sum(((R@np.r_[np.concatenate([o.raw[o.ix[c[z]]] for z in q]), o.num, o.v])**2).sum() for _, _, q, R in s.sp.box))
    def same(s, o): return s.key == o.key
    def count(s, full):
        A = s.A; tri = sum(R.shape[0]*R.shape[1]-R.shape[0]*(R.shape[0]-1)//2 if R.shape[0] <= R.shape[1] else R.size for R in A.R)+A.nc*A.nt*(A.nt+1)//2; r = dict(unknowns=A.n, matrix=int(tri), cells=len(s.sp.cell), points=s.np)
        if full: r['fill'] = iface.fill(A.S)['fill']
        return r
def knobs(words):
    """one change each in the first code"""
    import present, pr
    for w in words:
        if w == 'ng14': present.NG = 14
        elif w == 'ng12': present.NG = 12
        elif w == 'noramp': pr.RAMP = 1.
        elif w == 'wide': pr.RAMP = 1.6
        elif w == 'notie': pr.TIE = 0
        elif w == 'noown':
            f = pr.Space.ownset
            def g(s, only=None): f(s, only); s.bx = []
            pr.Space.ownset = g
        elif w[:4] == 'soft':                                   # rows of a small cut piece come in by its share of the cell instead of whole
            be = float(w[4:] or .1); f2 = pr.Space.matrices
            def g2(s):
                f2(s); H = s.tree.H[s.leaf]; a = np.minimum(s.area/(.5*H**2), 1.); c = be*(1/np.maximum(a, 1e-9)-1); s.C = (s.C+sp.diags(c[s.rowp])).tocsr(); return s
            pr.Space.matrices = g2
        elif w[:3] == 'pen':                                    # no exact rows at all: the same small give everywhere
            be = float(w[3:]); f3 = pr.Space.matrices
            def g3(s): f3(s); s.C = (s.C+be*sp.eye(s.C.shape[0])).tocsr(); return s
            pr.Space.matrices = g3
        elif w in ('row1', 'cut1'):                             # one row a piece (its volume) instead of three; everywhere, or at cut pieces only
            f4 = pr.Space.matrices
            def g4(s, w=w):
                f4(s); k = s.rows % 3 == 0; full = (s.area >= s.tree.H[s.leaf]**2*(1-1e-9))[s.rowp]; k = k | full if w == 'cut1' else k
                i = np.where(k)[0]; s.B = s.B[i]; s.C = s.C.tocsr()[i][:, i]; s.Ct = s.Ct.tocsr()[i][:, i]; s.rows = s.rows[i]; s.rsc = s.rsc[i]; s.rowp = s.rowp[i]; return s
            pr.Space.matrices = g4
        elif w[:4] == 'fine':                                   # all placed cells smaller (or larger) by one factor, outer cells as they were
            R1 = present.Ratio; ff = float(w[4:])
            present.Ratio = lambda B, h1, h2: R1(B, h1, h2*ff)
        elif w == 'flat':                                       # no small cells
            R0 = present.Ratio
            class Flat(R0):
                def __call__(q, X, H): return np.zeros(len(X))
            present.Ratio = Flat
        elif w not in ('fix', 'P', 'ride'): raise ValueError(w)
class Case:
    def __init__(c, k, h, form='P', words=(), ref=None):
        c.d = scn.draw(k) if not isinstance(k, dict) else k; c.k = c.d['k']; c.h = h; c.K = P if form[0] == 'P' else Z; c.off = tuple(h*np.array(c.d['off'])); c.goal = scn.goal(c.d); c.rat = None; c.ride = None; c.zoom = False
        if 'fix' in words:                                      # cells and their part strengths asked once, at the middle of the line
            import present; s = scn.line(h)[16]; B, _ = present.bodies(c.sc(s), np.zeros((1, 3))); c.rat = present.Ratio(B, h, h)
        if 'ride' in words: c.ride = True                       # the lattice goes with a body that is only shifted
    def sc(c, s): return scn.at(c.k, s, c.d)
    def new(c, s):
        if c.ride: a, b = (np.array(c.sc(x)['solids'][0]['ref']) for x in (0., s)); return c.K(c.sc(s), c.h, tuple(np.array(c.off)+b-a), c.rat)
        return c.K(c.sc(s), c.h, c.off, c.rat)
    def both(c, s, slope=True):
        z = c.new(s).solve(c.goal); r = dict(s=s, J=z.J)
        if slope:
            for d in (D0, 1e-7, 1e-8):
                a, b = c.new(s-d), c.new(s+d); sa, sb = a.same(z), b.same(z)
                if sa and sb:
                    r['g'] = z.sg*(b.en(z)-a.en(z))/2/d
                    if c.zoom and c.K is P: r['parts'] = [z.sg*(y-x)/2/d for x, y in zip(a.parts(z), b.parts(z))]; r['amount'] = z.parts(z)
                elif sa or sb: e0 = z.en(z); r['g'] = z.sg*((e0-a.en(z)) if sa else (b.en(z)-e0))/d; r['one'] = 1
                else: continue
                r['gd'] = d; break
        c.z = z; return r
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a'); w = FORM.split('+'); 
    if w[0] == 'P': knobs(w[1:])
    for job in sys.argv[3].split(','):                           # scene:h:places[:fd]
        q = job.split(':'); k, h, n = int(q[0]), float(q[1]), int(q[2]); fd = len(q) > 3; t = time.time(); c = Case(k, h, w[0], w[1:]); rows = []; r = dict(form=FORM, k=k, h=h)
        S = scn.line(h) if h >= .5 else scn.line(h, 17); S = S if n >= len(S) else [S[i] for i in np.unique(np.linspace(0, len(S)-1, n).round().astype(int))] if n > 1 else [S[len(S)//2]]
        if q[-1] == 'zoom': S = [h*(.41+.125*i/(n-1)) for i in range(n)]; fd = False; c.zoom = True      # an eighth of a cell, closely
        for i, s in enumerate(S):
            try:
                o = c.both(s)
                if i == 0: r['count'] = c.z.count(True)
                if fd and i == len(S)//2: o['fd'] = {'%g' % e: (c.new(s+e).solve(c.goal).J-c.new(s-e).solve(c.goal).J)/2/e for e in (.02*h, 1e-3, 1e-5, 1e-6)}
                rows.append(o)
            except Exception as e: rows.append(dict(s=s, bad=traceback.format_exc()[-400:]))
        r.update(rows=rows, sec=round(time.time()-t)); fo.write(json.dumps(r)+'\n'); fo.flush(); print(FORM, k, h, r['sec'], 's', r.get('count'), [q.get('J') and round(q['J'], 4) for q in rows][:4], [q.get('g') and round(q['g'], 3) for q in rows][:4], [q['fd'] for q in rows if 'fd' in q][:1], [q['bad'] for q in rows if 'bad' in q][:1], flush=True)
