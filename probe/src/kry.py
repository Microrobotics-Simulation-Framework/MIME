"""kry.py OUT every=N then run11's words: runs run11.py and, at every Nth unsymmetric solve (from the 9th), counts Krylov steps (GMRES to 1e-9 of the load, no restart up to 400)
on the step's own matrix with symmetric helpers, each factored exactly: H = the matrix's own symmetric part; D = its diagonal alone. skew_over_sym: the carrying's size against the symmetric part. The run's own numbers don't change."""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, step as st, rad, run11
OUT = sys.argv[1]; EV = int(sys.argv[2].split('=')[1]); L = []; n_ = [0]; raw = st.factor; busy = [0]
def look(Q, r, kind):
    n_[0] += 1
    if n_[0] < 9 or n_[0] % EV or not np.linalg.norm(r): return
    Q = Q.tocsr(); d = abs(Q.diagonal()); H = sp.csr_matrix((Q+Q.T)/2); o = dict(solve=n_[0], n=Q.shape[0], kind=kind)
    def go(name, f):
        it = [0]; cb = lambda q: it.__setitem__(0, it[0]+1); z, _ = sla.gmres(sla.LinearOperator(Q.shape, lambda v: np.ravel(f(Q@np.ravel(v)))), np.ravel(f(r)), rtol=1e-9, restart=400, maxiter=1, callback=cb, callback_type='pr_norm'); o[name] = it[0]; o[name+'_left'] = float(np.linalg.norm(Q@z-r)/np.linalg.norm(r))
    a = raw(H, True); go('H', a); K = sp.csr_matrix(Q-Q.T)/2; v = np.random.default_rng(1).standard_normal(len(r)); w = 1.
    for _ in range(30): u = np.ravel(a(K@v)); v = -np.ravel(a(K@u)); w = np.sqrt(abs(v@(H@v))); v = v/w
    o['skew_over_sym'] = float(np.sqrt(w)); a.free(); go('D', lambda v: v/d); L.append(o); print('KRY', json.dumps(o), flush=True); json.dump(L, open(OUT, 'w'))
told = st.told_solve
def told_solve(A, load, hold, val, spd, *u):
    if not spd: k = np.ones(A.shape[0], bool); k[hold] = False; k = np.flatnonzero(k); x = np.zeros(A.shape[0]); x[hold] = val[:, 0]; B = A.tocsr()[k]; look(B[:, k], load[k, 0]-B@x, 'carry')
    return told(A, load, hold, val, spd, *u)
st.told_solve = told_solve; call = rad.Pair.__call__
def both(s, load, val, **k): x = np.zeros(len(load)); x[s.hold] = val; look(s.Q, load[s.fr]-s.R@x, 'carry with friction'); return call(s, load, val, **k)
rad.Pair.__call__ = both
if __name__ == '__main__': run11.main(sys.argv[3:])
