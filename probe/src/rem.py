"""rem.py OUT level=.5 march=12: the corner scene places where the carrying solve failed: remainder, force, and the same solve done again with true pivoting"""
import sys, os, json, time, numpy as np; D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import scene10 as sc, form as fo, step as st
out = sys.argv[1]; o = dict(z.split('=') for z in sys.argv[2:]); lev = float(o.get('level', .5)); n = int(o.get('march', 12)); swap = o.get('mode') == 'swap'; dt = .05; d = sc.load('C1', 'fresh.json'); P0, V0 = sc.pose(d), sc.rate(d); nb = 2; l = 3
g = np.random.default_rng(100+l); way = g.normal(size=(nb, 3)); way /= abs(way).max(); way[:, :2] *= .7; s0 = g.uniform(-.3, .3)*.05; x12 = s0+.002*np.arange(13)/12; o_ = np.array([1, 0]) if swap else np.array([0, 1])
P = lambda t: np.asarray(P0(t))[o_]; V = lambda t: np.asarray(V0(t))[o_]; B = [d['bodies'][i] for i in o_]; F = fo.Form(d['room'], B, d['rho']['FLAGSHIP'], d['mu'], level=lev); m = st.March(F, np.array(d['q0'])[o_], P, V, alarm=False, log=lambda z: None); T0 = time.time(); LOG = []
import scipy.sparse as sp, scipy.sparse.linalg as sl
old = st.told_solve; REM = []; MODE = ['frozen']
def rest(A, load, told, x): w = A@x-load; w[told] = 0; return float(abs(w).max()/abs(load).max())
def told_solve(A, load, told, val, spd, U=None, c=None):
    """the frozen solve, its remainder read; 'mend': over 1e-10 it is solved again, by Krylov steps on the same factor's answer, then by a factor with true pivoting"""
    x, r = old(A, load, told, val, spd, U, c)
    if spd or U is not None: return x, r
    e = dict(frozen=rest(A, load, told, x)); t = time.time()
    if MODE[0] == 'mend' and not e['frozen'] < 1e-10:
        n_ = A.shape[0]; fr = np.ones(n_, bool); fr[told] = False; fr = np.flatnonzero(fr); A = A.tocsr(); B = A[fr][:, fr].tocsc(); w = 1/np.sqrt(abs(B.diagonal())); B = sp.csc_matrix(sp.diags(w)@B@sp.diags(w)); x = np.zeros_like(load); x[told] = val; b = (w*(load-A@x)[fr].T).T
        f = sl.splu(B, permc_spec=PERM, diag_pivot_thresh=1.); y = f.solve(b)
        for _ in range(3): y = y+f.solve(b-B@y)
        x[fr] = (w*y.T).T; r = (A@x)[told]-load[told]; e.update(mended=rest(A, load, told, x), fill=int(f.nnz), sec=time.time()-t)
    REM.append(e); return x, r
PERM = o.get('perm', 'COLAMD'); st.told_solve = told_solve; MARCH = []; MODE[0] = o.get('march_mode', 'frozen')
for i in range(n): REM.clear(); I = m.advance(dt); MARCH.append([dict(z) for z in REM]); print('step', i, MARCH[-1], '%.0f s' % (time.time()-T0), flush=True)
k = dict(m.__dict__); R = []; v1 = np.asarray(V0(k['t']+dt)); u = np.zeros((nb, 3)); u[:, :2] = v1[:, :2]/abs(v1[:, :2]).max(); u[:, 2] = way[:, 2]; u = u[o_]
def ev(name, e, mode):
    m.__dict__.update(k); t1 = k['t']+dt; m.pose = lambda t: P(t)+e*u*min(1., (t-k['t'])/dt); m.rate = lambda t: V(t)+e*u/dt; REM.clear(); MODE[0] = mode
    try: I = m.step(dt, m.pose(t1), m.rate(t1)); f = I['force'].reshape(-1, 3)[o_].ravel(); bk = [float(I['book1']/I['energy']), float(I['book2']/I['energy'])]
    except st.Stop as z: f = np.full(6, np.nan); bk = [str(z)]
    R.append(dict(name=name, mode=mode, force=f.tolist(), book=bk, rem=[dict(z) for z in REM])); json.dump(dict(march=MARCH, runs=R), open(out, 'w')); print(name, mode, f.round(4).tolist(), bk, REM, '%.0f s' % (time.time()-T0), flush=True)
a = x12[2]
for name, e in [('place2', a), ('place1', x12[1]), ('place2+1e-9', a+1e-9), ('place1+1e-9', x12[1]+1e-9), ('place5', x12[5])][:int(o.get('most', 5))]: [ev(name, e, q) for q in ('frozen', 'mend')]
