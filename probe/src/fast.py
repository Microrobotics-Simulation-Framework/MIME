"""fast.py: the frozen step with cheap changes, one at a time. The answer stays (up to the point rule). python fast.py OUT.json SCENE POINT STEP STEPS which,...
share: mass and carrying at the inner times from ONE visit of the points. once: the second pass solved with the first pass's factor as helper. d8, d6, d4, d2: 16, 12, 6, 3 points a triangle for 25; th2: pieces in films twice as wide. quiet: no alarm. old: as frozen."""
import sys, json, time, numpy as np, scipy.sparse as sp
import form as fo, step as st, scene10 as sc, run as rn
def rule8():
    o = [[1/3, 1/3, .144315607677787]]
    for a, w in ((.459292588292723, .095091634267285), (.170569307751760, .103217370534718), (.050547228317031, .032458497623198)): o += [[a, a, w], [a, 1-2*a, w], [1-2*a, a, w]]
    a, b = .008394777409958, .263112829634638; c = 1-a-b; return np.array(o+[[p, q, .027230314174435] for p, q in ((a, b), (b, a), (a, c), (c, a), (b, c), (c, b))])
def rule6():
    o = []
    for a, w in ((.249286745170910, .116786275726379), (.063089014491502, .050844906370207)): o += [[a, a, w], [a, 1-2*a, w], [1-2*a, a, w]]
    a, b = .053145049844817, .310352451033784; c = 1-a-b; return np.array(o+[[p, q, .082851075618374] for p, q in ((a, b), (b, a), (a, c), (c, a), (b, c), (c, b))])
fo.RULE[4] = (np.array([[a, a, w] for a, w in ((.445948490915965, .223381589678011), (.091576213509771, .109951743655322))]+[[a, 1-2*a, w] for a, w in ((.445948490915965, .223381589678011), (.091576213509771, .109951743655322))]+[[1-2*a, a, w] for a, w in ((.445948490915965, .223381589678011), (.091576213509771, .109951743655322))]), fo.gauss(3)); fo.RULE[2] = (np.array([[1/6, 1/6, 1/3], [2/3, 1/6, 1/3], [1/6, 2/3, 1/3]]), fo.gauss(2)); fo.RULE[8] = (rule8(), fo.gauss(5)); fo.RULE[6] = (rule6(), fo.gauss(4))
ITS = []
class Kept:
    """a factor used again as a helper: what is left is solved by the same factor, mixed by least squares (GMRES), until 1e-12 of the load"""
    def __init__(s, A): s.f = st.factor(A, False); s.free = s.f.free
    def solve(s, A, b, tol=1e-12, most=40):
        b = np.ravel(b); nb = np.linalg.norm(b)
        if nb == 0: ITS.append(0); return b
        x = np.ravel(s.f(b)); r = b-A@x; V, Z, H = [], [], np.zeros((most+1, most)); be = np.linalg.norm(r); V.append(r/be); n = 0
        for k in range(most):
            z = np.ravel(s.f(V[k])); w = A@z; Z.append(z)
            for j in range(k+1): H[j, k] = V[j]@w; w = w-H[j, k]*V[j]
            H[k+1, k] = np.linalg.norm(w); V.append(w/H[k+1, k]); e = np.zeros(k+2); e[0] = be; y, *_ = np.linalg.lstsq(H[:k+2, :k+1], e, rcond=None); n = k+1
            if np.linalg.norm(e-H[:k+2, :k+1]@y) < tol*nb: break
        ITS.append(n); return x+np.stack(Z, 1)@y
def make(which):
    share, once = 'share' in which, 'once' in which; src = open(st.__file__).read()
    if share:
        a = "g, Mt, *_ = s.mats(q, v, 1); geo.append((g, Mt, np.ravel(v)))"; assert a in src; src = src.replace(a, "F_ = s.F; crossed(F_, q); cc = F_.place(q, v); g = (cc, F_.pieces(cc)); geo.append([g, None, np.ravel(v)])")
        a = "N = F.sums(*g, 4, c)[2]; S2.append((N-N.T)/2 if s.skew else N)"; assert a in src; src = src.replace(a, "M_, _, N = F.sums(*g, 5 if k == 0 else 4, c); S2.append((N-N.T)/2)\n                if k == 0: geo[len(S2)-1][1] = M_+F.solids()+F.eps*F.weakm(g[0])[0]")
    if once:
        a = "y, r = told_solve(G, L, np.concatenate([told, told+n]), np.concatenate([val, val]), False)"; assert a in src
        src = src.replace(a, "t2 = np.concatenate([told, told+n]); fr = np.ones(2*n, bool); fr[t2] = False; fr = np.flatnonzero(fr); y = np.zeros_like(L); y[t2] = np.concatenate([val, val]); B = G[fr][:, fr].tocsr(); b = (L-G@y)[fr]\n        if s.kept is None: s.kept = Kept(B); y[fr] = np.ravel(s.kept.f(b))[:, None]\n        else: y[fr] = s.kept.solve(B, b)[:, None]; s.kept.free(); s.kept = None\n        r = (G@y-L)[t2]")
    m = type(st)('fast_step'); m.__file__ = st.__file__; exec(compile(src, 'step+'+'+'.join(which), 'exec'), m.__dict__); m.Kept = Kept; m.March.kept = None; return m
def march(name, pt, dt, n, which):
    d = sc.load(name); rho = d['rho'][pt]; F = fo.Form(d['room'], d['bodies'], rho, d['mu'], degree=next((int(w[1:]) for w in which if w[0] == 'd'), 10), theta=next((float(w[2:]) for w in which if w[:2] == 'th'), 1.), n=64 if pt == 'HARD' else 32); m = make(which); free = d['move']['kind'] == 'free'
    if free: F = fo.Form(d['room'], d['bodies'], rho, d['mu'], degree=F.degree, theta=F.theta, n=64 if pt == 'HARD' else 32, mass=sc.mass(d, rho))
    M = m.March(F, d['q0'], push_mean=sc.push_mean(d, rho), free=range(len(d['bodies'])), alarm='quiet' not in which, log=print) if free else m.March(F, d['q0'], sc.pose(d), sc.rate(d), alarm='quiet' not in which, log=print); ITS.clear(); w = []; f = []
    for i in range(n): t = time.perf_counter(); h = M.advance(dt); w.append(time.perf_counter()-t); f.append((h['v'].ravel() if free else h['force']).tolist())
    return dict(which=which, wall=w, force=f, its=list(ITS), book1=[h['book1'] for h in M.hist], points=h['points'], trials=[q['trials'] for q in M.hist], gap=[q['gap'] for q in M.hist], n=F.n)
if __name__ == '__main__':
    out, name, pt, dt, n = sys.argv[1:6]; R = []
    for w in sys.argv[6].split(','):
        R.append(march(name, pt, float(dt), int(n), w.split('+'))); r = R[-1]; f, g = np.array(r['force']), np.array(R[0]['force']); r['off'] = float((abs(f-g).max(1)/abs(g).max(1)).max()); print('%-12s %-24s wall %.2f (each %s)  points %d  force off the first by %.1e  helper steps %s books %.0e' % (name, w, np.median(r['wall'][1:]), np.round(r['wall'], 2), r['points'], r['off'], r['its'], max(map(abs, r['book1']))), flush=True); json.dump(R, open(out, 'w'))
