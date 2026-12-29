"""python films.py OUT key=val,... scene ...   seat R7ACN's scenes, loads, reference and speeds (att.py), the form with the ladder in place of marks and corner lists. gr: growth of the triangles with the way from a feature (a function of size h lives up to (r + 2) h away, so .2). keys: k, r, inner, drop=2.3, bod=01 (which bodies get it), old=1 (R7CON's marks: not here, see r7acn's own table); q (reference), qp, ng
scene kinds: those of att.py and  post:g:mu:off (stiff post .3 wide on a block, R7CON's)"""
import sys, json, time, resource, numpy as np
import att, foot, lad, scipy.linalg as la
from att import *
_F = foot.Foot; Q = {'F': None, 'n': 0}
class G(_F):
    def __init__(s, *a, **q):
        i = Q['n']; Q['n'] += 1; q.update(marks=0, rf=5.)
        if Q['F'] is not None: q['lads'] = Q['F'][i]
        else: q['fine'] = 0
        super().__init__(*a, **q)
att.Foot = G; WL = []                          # WL: the water's lengths, if not the form's own (ls=n: halved n times from .5; default .5, .1)
_S = att.FScene
class S(_S):
    def __init__(s, *a, **q): super().__init__(*a, **({**q, 'Ls': tuple(WL)} if WL else q))
att.FScene = S
_b = att.build
def build(t, o, q=1.):
    Q['n'] = 0; k, *a = t.split(':')
    if k == 'post':                                # R7CON's post through the pair-of-blocks scene
        g, mu, off = a[0], float(a[1]), float(a[2]) if len(a) > 2 else 0.; bx = att.boxshape; att.boxshape = lambda A, B: bx(.3, 1.) if A == 1.2 else bx(A, B); r0 = _duo(g, mu, off, o, q); att.boxshape = bx; r0.name = t; return r0
    return _b(t, o, q)
def _duo(g, mu, off, o, q):
    src = _b.__globals__; f = _b(f'duo:{g}:{mu}:1e6:{.13+off}', o, q); g = float(g); x0, x1 = 4.23+off-.15, 4.23+off+.15; e = .3*g*q*float(o.get('ef', 1)); x = grade(x0, x1, [(x0, e), (x1, e)], .1*q); f.films = [(np.c_[x, 0*x+2.9], np.c_[x, 0*x+2.9+g])]; f.crit = [(*z, .3*g) for y in (2.9, 2.9+g) for z in ((x0, y), (x1, y))]+[(*p, .012) for P in f.W for p in P if len(P) < 9]; f.pair = [(0, 1, (4.23+off, 2.9), 0.)]
    A, B = f.films[0]; n = len(A); f.jp = [(A[n//2], B[n//2])]; c = A[:, 0]-A[0, 0]; at = lambda z: abs(c-z).argmin(); i, j = at(.25*c[-1]), at(.75*c[-1]); f.cols = [((A[i], B[i]), (A[j], B[j]), c[j]-c[i])]; return f
class finer:                                       # film columns as small as the smallest functions beside them (rounds: their outline too)
    def __init__(s, o): s.a = float(o.get('gr', .15)); s.c = min(1., float(o.get('k', .1))/.3*float(o.get('hs', 1)))
    def __enter__(s): s.g = g0 = att.grade; c, aa = s.c, s.a; att.grade = globals()['grade'] = lambda s0, s1, cs, hm, a=.35: g0(s0, s1, [(z, h*c) for z, h in cs], hm, aa)
    def __exit__(s, *a): att.grade = globals()['grade'] = s.g
def make(t, o):
    WL[:] = [.5**(j+1) for j in range(int(o.get('ls', 0)))]
    Q['F'] = None; r = build(t, o)
    if not int(o.get('lad', 1)): r.F = None; return r
    lad.SET.clear(); lad.SET.update(k=o.get('k', '.1'), r=o.get('r', '5'), inner=int(o.get('inner', 0)), prune=int(o.get('prune', 1)), gz=o.get('gz', '1'), mid=o.get('mid', 0), drop=tuple(int(z) for z in o['drop'].split('.')) if 'drop' in o else ()); W = [z.world() for z in r.b]; F = lad.feats(W, ROOM, .5*float(o.get('f', 1))); R = []
    for i, (b, z) in enumerate(zip(r.b, F)):
        if str(i) not in o.get('bod', '0123'): z = []
        X = [b.mp.inv(np.array([p])) for p, _ in z]; R.append([(float(x[0][0]), float(y[0][0]), l) for (x, y), (_, l) in zip(X, z)]); F[i] = z
    Q['F'] = R; r = build(t, o); r.F = F; Q['F'] = None; return r
def points(r, o):                                  # triangles as small as the smallest functions beside them
    k = float(o.get('k', .1)); h = float(o.get('hs', 1)); q = float(o.get('qp', 1.2)); c = min(1., k/.3*h); Q['F'] = None; z = build(r.name, o, q); cr = [(x, y, e*c) for x, y, e in z.crit]+[(*p, k*l*h) for G_ in (r.F or []) for p, l in G_]
    return mpts(mine.mesh([P for P in r.W], z.films, cr, ROOM, q, 1, a=float(o.get('gr', .15))), int(o.get('ng', 5)))
def order(x): q = (x*6).astype(int); return np.lexsort((x[:, 1], q[:, 1], q[:, 0]))
def solve(s, x, w, lab, L, delta=1e-12, chunk=4000):       # rows factored without squaring; dead and empty columns never stored
    o = order(x); x, w, lab = x[o], w[o], lab[o]; live = np.flatnonzero(~s.dead_); pos = np.full(s.N, -1); pos[live] = np.arange(len(live)); n = len(live); F = np.zeros((s.N, len(L))); R = np.zeros((int(1.6*n)+2000, n)); top = 0
    for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
        gx, gy, xx, xy, yy, _ = s.rows(x[q], lab[q]); mu = np.full(len(q), s.mu)
        for i, b in enumerate(s.b): mu[lab[q] == i+1] = b.mu
        a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]).tocsc(); c = np.flatnonzero(np.diff(A.indptr)); c = c[pos[c] >= 0]; D = A[:, c].toarray()
        for j, (i, f) in enumerate(L):
            t = lab[q] == i+1
            if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
        if len(D) > len(c): D = la.qr(D, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)]
        if top+len(D) > len(R): z = la.qr(R[:top], mode='r', check_finite=False)[0][:n]; R[:] = 0; R[:len(z)] = z; top = len(z)
        if top+len(D) > len(R): R = np.r_[R, np.zeros((len(D), n))]
        R[np.ix_(np.arange(top, top+len(D)), pos[c])] = D; top += len(D)
    R = la.qr(R[:top], mode='r', overwrite_a=True, check_finite=False)[0][:n]; dg = np.sqrt((R**2).sum(0)); i = np.flatnonzero(dg > 1e-13*dg.max()); d = 1/dg[i]; b = d[:, None]*F[live[i]]; out = []
    for de in (delta, 10*delta): U = la.qr(np.r_[R[:, i]*d, de*np.eye(len(i))], mode='r', overwrite_a=True, check_finite=False)[0][:len(i)]; y = la.solve_triangular(U, b, trans='T'); z = la.solve_triangular(U, y); c = np.zeros_like(F); c[live[i]] = d[:, None]*z; out.append((y.T@y, c))
    return out, len(i)
def run(t, o):
    t0 = time.time(); Q['F'] = None; r0 = build(t, o); L0 = lds(r0)
    with finer(o): r = make(t, o)
    L = lds(r); d = dict(task=t, set=o, names=r.names, ns=r.ns); T = r.T; qs = [float(z) for z in o.get('q', '1.6/1.2').split('/')]
    A = [truth(r0, t, o, L0, q, 3) for q in qs]; R = A[-1]; d |= dict(T=np.diag(R.P).tolist(), own=dp(A[0].P, R.P).round(3).tolist(), ownm=mixt(A[0].P, R.P, r.ns), bad=R.bad, JT=R.J.tolist(), J0=A[0].J.tolist(), CT=R.C.tolist(), C0=A[0].C.tolist(), tri=R.nt); t1 = time.time()
    
    with finer(o): x, w, lab = points(r, o)
    print('n', r.sc.N, 'pts', len(x), 'depth', [len(b.fine) for b in r.b], 'features', [len(z) for z in r.F or []], flush=True); (u, v), n = solve(r.sc, x, w, lab, L); d |= dict(pts=len(x), n=n, own_n=[int(b.nt+b.nq+b.nx) for b in r.b], depth=[len(b.fine) for b in r.b], feat=[[(*map(float, p), l) for p, l in z] for z in r.F or []])
    for nm, (P, c) in (('', u), ('b', v)):
        P = T.T@P@T; c = c@T
        def vel(y): g = r.sc.rows(y, np.zeros(len(y), int)); return np.stack([g[1]@c, -(g[0]@c)], 1)
        ab = r.jp; q = [vel(np.array([np.array(a)+(np.array(b)-a)*z for a, b in ab])) for z in (.001, .999, .5)]; d |= {'err'+nm: dp(P, R.P).round(3).tolist(), 'mix'+nm: mixt(P, R.P, r.ns), 'J'+nm: jumps(r, extr(q[0], q[1], q[2], 0), extr(q[0], q[1], q[2], 1)).tolist(), 'C'+nm: close_(r, vel).tolist()}
    d['sec'] = [round(t1-t0), round(time.time()-t1)]; d['gib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1); return d
att.build = build
def show(d):
    m = lambda v: max(v, key=abs); n = d['names']; j = [i for i, z in enumerate(n) if z.startswith('press')]; s = [i for i, z in enumerate(n) if z.startswith('slide')]; f = lambda a, b: '/'.join('%.2f' % (u/v if v else np.nan) for u, v in zip(a, b)); c = lambda k, J=j: [d[k][min(a, len(d[k])-1)][i] for a, i in enumerate(J)] if d[k] else [np.nan]; e = lambda k: [d[k][min(a, len(d[k])-1)][1][i] for a, i in enumerate(s)]
    print('%-40s %-22s load %6.2f (%s) mix %6.2f | closing x%s (judge x%s) sliding x%s (x%s) | solve*10: %.2f x%s | own %.2f %.2f n%d pts%d depth %s %s %.1fG' % (d['task'], ','.join(f'{a}={b}' for a, b in d['set'].items() if a in ('k', 'r', 'drop', 'inner', 'bod', 'lad', 'f', 'ng', 'hs', 'qp')), m(d['err']), n[int(np.argmax(np.abs(d['err'])))], m(d['mix']), f(c('C'), c('CT')), f(c('C0'), c('CT')), f(e('J'), e('JT')), f(e('J0'), e('JT')), m(d['errb']), f(c('Cb'), c('CT')), m(d['own']), m(d['ownm']), d['n'], d['pts'], d['depth'], d['sec'], d['gib']), flush=True)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); o = dict(z.split('=') for z in sys.argv[2].split(',') if z)
    for t in sys.argv[3:]:
        try: d = run(t, o); show(d)
        except Exception as e: import traceback; traceback.print_exc(); d = dict(task=t, set=o, fail=repr(e)[:200]); print(t, 'FAIL', flush=True)
        out.write(json.dumps(d)+'\n'); out.flush()
