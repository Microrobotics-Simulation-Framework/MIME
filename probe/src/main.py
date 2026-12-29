"""python main.py OUT SEED names(a/b/..) key=val,...     seat R7SLD: one scene after another, the ladder form (L) and the scored form with marks and corner list (M1), same judge.
names: those of scenes7.py (s, b, c, o) and f<k>: the k-th film of draw(). keys: f=1/.5, form=L/M1, seedless scene lists by films=task/task for tries
Form files (lad, foot, two, films, ..) are unchanged copies; here only: draw, sums by dense blocks (same numbers), the second reading, the table."""
import os, sys, json, time, resource, multiprocessing as mp, numpy as np, scipy.linalg as la, scipy.sparse as sp, traceback
import films, two, foot, att, scenes7, look
from films import order
from judge import judge
from score import sc_
from con import mixt, dp
CORES = int(os.environ.get('CORES', '4')); LAD = dict(k='.1', r='5', ng='8', gr='.1')
def draw(seed):                                    # 12 films: round on round, corners (wedge, past each other, round over an edge), post, three films; each kind once in each third of the gap's range
    r = np.random.default_rng([seed, 9000]); g = lambda k: '%.3g' % 10**r.uniform(*[(-2.7, -1), (-4.3, -2.7), (-6, -4.3)][k]); m = lambda: '%.3g' % (1e6 if r.random() < .2 else 10**r.uniform(1.5, 4)); u = lambda a, b: '%.3g' % r.uniform(a, b); out = []; p = r.permutation(3)
    for k in range(3):
        G = g(k); c = {0: lambda: ['wedge', g(k), m(), m(), u(-.25, .25)], 1: lambda: ['pass', g(k), m(), m(), '%.3g' % (r.choice([-1, 1])*10**r.uniform(-4, -1))], 2: lambda: ['edge', g(k), m(), m(), u(-.1, .1)]}[int(p[k])]()
        out += [['rr', g(k), m(), m(), u(-1.2, 1.2)], c, ['post', g(k), '%.3g' % 10**r.uniform(1.5, 4.5), u(-.6, .4)], ['tee', G, m(), m(), m(), '%.3g' % (float(G)*10**r.uniform(-.5, .5))]]
    return [':'.join(z) for z in out]
def share(job):                                   # one worker's chunks; the scene comes by fork
    sc, x, w, lab, L, parts = SHARED; K = np.zeros((sc.N, sc.N)); F = np.zeros((sc.N, len(L))); nf = 0
    for q in parts[job::CORES]:
        A, gx, gy = grow(sc, x[q], w[q], lab[q]); nf = max(nf, int(np.diff(gx.indptr).max())); A = A.tocsc(); c = np.flatnonzero(np.diff(A.indptr)); D = A[:, c].toarray(); K[np.ix_(c, c)] += D.T@D
        for j, (i, f) in enumerate(L):
            t = lab[q] == i+1
            if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
    np.save('part%d_%d.npy' % (os.getpid(), job), K); return 'part%d_%d.npy' % (os.getpid(), job), F, nf
def blocks(sc, x, w, lab, L, chunk=3000):          # foot.assemble's sums, on the columns alive in a chunk, chunks shared out
    global SHARED
    o = order(x); x, w, lab = x[o], w[o], lab[o]; SHARED = sc, x, w, lab, L, np.array_split(np.arange(len(x)), max(1, len(x)//chunk)); K = np.zeros((sc.N, sc.N)); F = 0; sc.nf = 0
    with mp.get_context('fork').Pool(CORES) as p:
        for f, F_, nf in p.imap_unordered(share, range(CORES)): z = np.load(f, mmap_mode='r'); K += z; del z; os.remove(f); F = F+F_; sc.nf = max(sc.nf, nf)
    sc.K, sc.F = K, F
def grow(sc, x, w, lab):
    gx, gy, xx, xy, yy, _ = sc.rows(x, lab); mu = np.full(len(x), sc.mu); m = np.full(len(x), sc.rho)
    for i, b in enumerate(sc.b): t = lab == i+1; mu[t] = b.mu; m[t] += b.rho
    a = np.sqrt(w*mu); return sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]+([sp.diags(np.sqrt(w*m))@gx, sp.diags(np.sqrt(w*m))@gy] if m.any() else [])).tocsr(), gx, gy
def look2(job):
    sc, c, x, w, lab, parts = SHARED; E = np.zeros((c.shape[1],)*2)
    for q in parts[job::CORES]: z = grow(sc, x[q], w[q], lab[q])[0]@c; E += z.T@z
    return E
def again(sc, c, P, x, w, lab):                    # second reading: power of the solved flow at other points, over the first; worst load, worst mixture (points the solve missed: large)
    global SHARED
    SHARED = sc, c, x, w, lab, np.array_split(order(x), max(1, len(x)//5000))
    with mp.get_context('fork').Pool(CORES) as p: E = sum(p.map(look2, range(CORES)))
    d = 1/np.sqrt(np.diag(P)); P = (P+P.T)/2*d*d[:, None]; E = E*d*d[:, None]; w_, V = la.eigh(P); k = w_ > 1e-7*w_.max(); V = V[:, k]/np.sqrt(w_[k]); e = 100*la.eigvalsh(V.T@E@V)-100; s = 100*np.diag(E)/np.diag(P)-100; return [round(float(s[abs(s).argmax()]), 2), round(float(e[abs(e).argmax()]), 2)]
def tri_(job):                                     # films.solve's rows and running triangles, one worker's chunks
    s, x, w, lab, L, parts, live, pos = SHARED; n = len(live); F = np.zeros((s.N, len(L))); R = np.zeros((int(1.4*n)+2000, n)); top = 0
    for q in parts[job::CORES]:
        A, gx, gy = grow(s, x[q], w[q], lab[q]); A = A.tocsc(); c = np.flatnonzero(np.diff(A.indptr)); c = c[pos[c] >= 0]; D = A[:, c].toarray()
        for j, (i, f) in enumerate(L):
            t = lab[q] == i+1
            if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
        if len(D) > len(c): D = la.qr(D, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)]
        if top+len(D) > len(R): z = la.qr(R[:top], mode='r', check_finite=False)[0][:n]; R[:] = 0; R[:len(z)] = z; top = len(z)
        if top+len(D) > len(R): R = np.r_[R, np.zeros((len(D), n))]
        R[np.ix_(np.arange(top, top+len(D)), pos[c])] = D; top += len(D)
    f = 'tri%d_%d.npy' % (os.getpid(), job); np.save(f, la.qr(R[:top], mode='r', overwrite_a=True, check_finite=False)[0][:n]); return f, F
def careful(s, x, w, lab, L, delta=1e-12, chunk=4000):     # films.solve with the chunks shared out (same factor to roundoff)
    global SHARED
    o = order(x); x, w, lab = x[o], w[o], lab[o]; live = np.flatnonzero(~s.dead_); pos = np.full(s.N, -1); pos[live] = np.arange(len(live)); n = len(live); F = 0; R = None; SHARED = s, x, w, lab, L, np.array_split(np.arange(len(x)), max(1, len(x)//chunk)), live, pos
    with mp.get_context('fork').Pool(CORES) as p:
        for f, F_ in p.imap_unordered(tri_, range(CORES)): z = np.load(f); os.remove(f); F = F+F_; R = z if R is None else la.qr(np.r_[R, z], mode='r', overwrite_a=True, check_finite=False)[0][:n]
    dg = np.sqrt((R**2).sum(0)); i = np.flatnonzero(dg > 1e-13*dg.max()); d = 1/dg[i]; b = d[:, None]*F[live[i]]; out = []
    for de in (delta, 10*delta): U = la.qr(np.r_[R[:, i]*d, de*np.eye(len(i))], mode='r', overwrite_a=True, check_finite=False)[0][:len(i)]; y = la.solve_triangular(U, b, trans='T'); z = la.solve_triangular(U, y); c = np.zeros_like(F); c[live[i]] = d[:, None]*z; out.append((y.T@y, c))
    return out, len(i)
def slots(name, seed, o, f, st):                   # scenes7's kinds
    out = {}; fm = o.get('form', 'L/M1').split('/')
    for form in fm:
        t = time.time(); oL = dict(LAD, **{k: v for k, v in o.items() if k in ('k', 'r', 'ng', 'gr')})
        if form == 'L': sc, d, pry, F = two.scene(seed, name, f, oL)
        else: sc, d, pry = scenes7.get(seed, name, f, rf=5., marks=2, ccut=1, fine=4); F = None
        W = [b.world() for b in sc.b]; L = scenes7.ld(sc); nb = len(L)
        if pry: L = L+[(0, pry(sc.b[0]))]
        if 'ref' not in st: st['ref'], co, st['tri'] = judge(W, [b.mu for b in sc.b], L, sc.room, sc.rho); st['own'] = sc_(co, st['ref'], nb); st['tj'] = round(time.time()-t); t = time.time()
        if form == 'L': x, w, lab = two.points(sc, W, F, float(oL['k']), int(oL['ng']), f, float(oL['gr']))
        else: x, w, lab = scenes7.pts(sc, W, 5, f)
        print(name, form, f, 'n', sc.N, 'pts', len(x), 'depth', [len(b.fine) for b in sc.b], flush=True); blocks(sc, x, w, lab, L); ta = time.time()-t; sc.solve(reg=1e-10); P10 = sc.P; sc.solve(reg=1e-12); sc.K = None; r = dict(**d, **sc_(sc.P, st['ref'], nb), lift10=round(float(100*abs(np.diag(P10)/np.diag(sc.P)-1).max()), 3), own=st['own'], tri=st['tri'], n=sc.nlive, nf=sc.nf, pts=len(x), depth=[len(b.fine) for b in sc.b])
        t = time.time(); y = two.points(sc, W, F, float(oL['k']), int(oL['ng'])-2, f, .8*float(oL['gr'])) if form == 'L' else look.mpts(look.msh(sc, W, .4, .07, .3*min(1, 1.4*f), .0035, .8, 2.5), 6); r['second'] = again(sc, sc.c[:, :nb], sc.P[:nb, :nb], *y); r['pts2'] = len(y[0]); r['sec'] = [st['tj'], round(ta), round(time.time()-t)]; out[form] = r; yield form, r
def film(t, o, f, st):
    oL = dict(LAD, f=str(f), **{k: v for k, v in o.items() if k in ('k', 'r', 'ng', 'gr')}); o1 = {k: v for k, v in oL.items() if k != 'f'}; rL = None
    if 'ref' not in st:
        t0 = time.time(); films.Q['F'] = None; r0 = films.build(t, o1); L0 = att.lds(r0); A = [att.truth(r0, t, o1, L0, q, 3) for q in (1.6, 1.2)]; st['ref'] = A[1]; st['own'] = dict(err=dp(A[0].P, A[1].P).round(2).tolist(), mix=mixt(A[0].P, A[1].P, r0.ns)); st['cl0'] = A[0].C.tolist(); st['tj'] = round(time.time()-t0)
    R = st['ref']
    with films.finer(oL): rL = films.make(t, oL); x, w, lab = films.points(rL, oL); y = films.points(rL, dict(oL, qp='1', gr=str(.8*float(oL['gr'])), ng=str(int(oL['ng'])-2)))        # outlines of rounds follow finer's own growth: the same for both nets
    for form in o.get('form', 'L/M1').split('/'):
        t0 = time.time()
        with films.finer(oL): r = rL if form == 'L' else marked(t, oL)
        L = att.lds(r); (u, v), n = careful(r.sc, x, w, lab, L); T = r.T; out = {}
        for nm, (P, c) in (('', u), ('b', v)):
            P = T.T@P@T; c_ = c@T
            def vel(z): g = r.sc.rows(z, np.zeros(len(z), int)); return np.stack([g[1]@c_, -(g[0]@c_)], 1)
            out[nm] = P, att.close_(r, vel), c
        P = out[''][0]; e = dp(P, R.P); j = [i for i, z in enumerate(r.names) if z.startswith('press')]; pr = [t.split(":")[0]]; fi = {'tee': {'press02': 0, 'press12': 1, 'press01': 2}, 'tri': {'press01': 0, 'press12': 1, 'press02': 2}}.get(pr[0], {})
        cl = {r.names[i]: [float('%.4g' % C[fi.get(r.names[i], 0)][i]) for C in (out[''][1], out['b'][1], R.C, np.array(st['cl0']))] for i in j if len(R.C)}
        d = dict(kind='film', task=t, gap=float(t.split(':')[1]), names=r.names, err=e.round(2).tolist(), mix=mixt(P, R.P, r.ns), lift10=round(float(abs(dp(out['b'][0], P)).max()), 3), own=st['own'], tri=R.nt, close=cl, n=n, pts=len(x), depth=[len(b.fine) for b in r.b]); t1 = time.time(); ns = r.ns; d['second'] = again(r.sc, out[''][2][:, :ns], u[0][:ns, :ns], *y); d['pts2'] = len(y[0]); d['sec'] = [st['tj'], round(t1-t0), round(time.time()-t1)]; yield form, d
def marked(t, o):                                  # the form with marks and corner list on the same bodies: r7sin's M1 settings
    F0 = foot.Foot; S0 = foot.FScene; a, b = att.Foot, att.FScene
    att.Foot = lambda *p, **q: F0(*p, **{**q, 'marks': 2, 'rf': 5., 'fine': 4, 'ccut': 1}); att.FScene = lambda *p, **q: S0(*p, **{k: v for k, v in q.items() if k not in ('pose', 'marks')})
    try: return films.build(t, o)
    finally: att.Foot, att.FScene = a, b
def main(out, seed, names, o):
    D = draw(seed)
    for name in names:
        st = {}
        for f in [float(v) for v in o.get('f', '1').split('/')]:
            try:
                for form, r in (film(D[int(name[1:])] if name[0] == 'f' else name, o, f, st) if name[0] == 'f' or ':' in name else slots(name, seed, o, f, st)):
                    r = dict(name=name, form=form, cell=f, set=o, **r, gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)); print(json.dumps(r), flush=True); open(out, 'a').write(json.dumps(r)+'\n')
            except Exception as ex: traceback.print_exc(); open(out, 'a').write(json.dumps(dict(name=name, cell=f, set=o, failed=repr(ex)[:200]))+'\n')
if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]), sys.argv[3].split('/'), dict(v.split('=') for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else {})
