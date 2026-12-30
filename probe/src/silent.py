"""silent.py: planted faults that a program ought to speak about. python silent.py FORM -> what it says and by how much the answer moves"""
import sys, os, copy, numpy as np, warnings
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H+'/joi']
import scene9
def show(tag, r, r0):
    P, w = r; P0 = r0[0]; d = 100*np.nanmax(abs(np.diag(P)/np.diag(P0)-1)) if np.shape(P) == np.shape(P0) else np.nan; print('%-44s finite %s, off by %.3g %%, diagonal %s, says: %s' % (tag, bool(np.isfinite(P).all()), d, np.array2string(np.diag(P)[:3], precision=5) if np.ndim(P) == 2 else '-', w or 'NOTHING'), flush=True)
def guard(f):
    try: return f()
    except Exception as e: return np.array(np.nan), 'STOPS: %s %s' % (type(e).__name__, str(e)[:90])
def poison(k0=None, at=0, n=1):                    # put a not-a-number into one stored entry of the rows of one call
    st = dict(k=0)
    def do(G):
        st['k'] += 1
        if st['k'] == 3: g = G[at]; i = len(g.data)//2 if k0 is None else k0; g.data = g.data.astype(float).copy(); g.data[i:i+n] = np.nan
        return G
    return do
def disc(point='REST'): return scene9.one('sweep-disc-x', 0., point)
def rev(S): S = copy.deepcopy(S); b = S.bodies[0]; b.outline = b.outline[::-1].copy(); b.rest = b.rest[::-1].copy(); return S
def twin(S, d=.3): S = scene9.one('pair', 0., 'REST'); b = S.bodies[1]; t = np.array(d)*(S.bodies[0].pose.c-b.pose.c); b.outline = b.outline+t; b.pose.c = b.pose.c+t; b.mid = b.mid+t; return S     # second disc pushed into the first
def far(S): S = copy.deepcopy(S); b = S.bodies[0]; t = np.array([-3.6, 0]); b.outline = b.outline+t; b.pose.c = b.pose.c+t; b.mid = b.mid+t; return S     # a body half through the wall
def scene_forms(name):
    if name in 'CB':
        M = __import__('form1c' if name == 'C' else 'form1b'); real = M.Form.rows
        def hurt(do): 
            def rows(s, x, lab): G, a, b = real(s, x, lab); return do(G), a, b
            return rows
    elif name == 'STR': M = __import__('formstr'); real = M.Form.rows; hurt = lambda do: (lambda s, x: do(real(s, x)))
    else: import joi8 as M, form as F; M.Form = F.Form; real = F.Form.rows; hurt = lambda do: (lambda s, x, lab, X=None: do(real(s, x, lab, X)))
    run = lambda S: (lambda r: (r['P'], r['warn']))(M.solve(S, 1.))
    S = disc(); r0 = run(S); print(name, 'clean', np.diag(r0[0])[:3], 'says', r0[1], flush=True)
    if len(sys.argv) > 2: return more(name, run, r0, S)
    for at in (1, 4): M.Form.rows = hurt(poison(at=at)); show('one not-a-number, derivative %d' % at, guard(lambda: run(S)), r0)
    M.Form.rows = hurt(poison(at=4, n=200)); show('two hundred', guard(lambda: run(S)), r0); M.Form.rows = real
    show('outline the other way round', guard(lambda: run(rev(S))), r0); S2 = scene9.one('pair', 0., 'REST'); r2 = guard(lambda: run(S2)); print('pair clean', np.diag(r2[0])[:6] if np.ndim(r2[0]) else '', r2[1]); show('two discs pushed into each other', guard(lambda: run(twin(S))), r2); show('a body half through the wall', guard(lambda: run(far(S))), r0)
def more(name, run, r0, S):
    show('outline the other way round', guard(lambda: run(rev(S))), r0); r2 = guard(lambda: run(scene9.one('pair', 0., 'REST'))); show('two discs pushed into each other', guard(lambda: run(twin(S))), r2); show('a body half through the wall', guard(lambda: run(far(S))), r0)
def fade(name='fade9'):
    M = __import__(name); F = M.Form(dict(R=.8), (8., 6.), 2000.); q = np.array([3.65, 3.05, 0.]); f = lambda q, F=F: (M.one(F, q, 2000.)['R'], None); r0 = f(q); real = M.Form.tables; print('FADE clean', np.diag(r0[0]), flush=True)
    for at in (0, 3): M.Form.tables = lambda s, q, W0=None, at=at: bad(real(s, q, W0), at); show('one not-a-number, derivative %d' % at, guard(lambda: f(q)), r0)
    M.Form.tables = lambda s, q, W0=None: bad(real(s, q, W0), 3, 200); show('two hundred', guard(lambda: f(q)), r0); M.Form.tables = real
    for d in (1.2, .5, .1): show('disc %.1f from the wall (no rule for it)' % d, guard(lambda: f(np.array([.8+d, 3.05, 0.]))), r0)
    show('a body half through the wall', guard(lambda: f(np.array([.05, 3.05, 0.]))), r0)
def bad(T, at, n=1): g = T[at]; g.data = g.data.copy(); i = len(g.data)//2; g.data[i:i+n] = np.nan; return T
def add():
    import run9add as R, two as M; F = R.form('disc', 1., 2000., L=(8, 6)); q = np.array([3.65, 3.05, 0.]); f = lambda q: (np.array([M.held(F, q, 2000., v) for v in np.eye(3)]), None); r0 = f(q); real = M.Two.rows; print('ADD clean', np.diag(r0[0]), flush=True)
    def hurt(at, n=1):
        def rows(s, c, v=(0, 0, 0)): r = real(s, c, v); z = r[1][1][at]; z = r[1][1][at] = z.copy(); z.ravel()[z.size//2:z.size//2+n] = np.nan; return r
        return rows
    for at in (0, 3): M.Two.rows = hurt(at); show('one not-a-number, derivative %d' % at, guard(lambda: f(q)), r0)
    M.Two.rows = hurt(3, 200); show('two hundred', guard(lambda: f(q)), r0); M.Two.rows = real
    for d in (1.2, .5, .1, .001): show('disc %.3f from the wall' % d, guard(lambda: f(np.array([.8+d, 3.05, 0.]))), r0)
    show('a body half through the wall', guard(lambda: f(np.array([.05, 3.05, 0.]))), r0)
def gap():
    import room2 as M; from room import rest; A, B, t, n = M.scene(.001, 0., np.pi/4, nth=128, neta=4, L=.25, delta=.4); f = lambda: (rest(M.build(A, B, M.Room()), smass=1280.)['R'], None); r0 = f(); real = M.room_jet; print('GAP clean', np.diag(r0[0])[:3], flush=True)
    def hurt(n):
        def g(rm, X, ins): j, d, ok = real(rm, X, ins); j = list(j); z = j[3].copy(); z.ravel()[z.size//2:z.size//2+n] = np.nan; j[3] = z; return tuple(j), d, ok
        return g
    for n in (1, 200): M.room_jet = hurt(n); show('%d not-a-number' % n, guard(f), r0)
    M.room_jet = real
    for L in (.6, 1.2): A2, B2, *_ = M.scene(.001, 0., np.pi/4, nth=128, neta=4, L=L, delta=.4); show('layer %.1f, too thick for its rule' % L, guard(lambda: (rest(M.build(A2, B2, M.Room()), smass=1280.)['R'], None)), r0)
k = sys.argv[1]; {'FADE': fade, 'FADE2': lambda: fade('fade9b'), 'ADD': add, 'GAP': gap}.get(k, lambda: scene_forms(k))()
