"""helpers.py SCENES NAME POINT STEP OUT [options]: runs run.py and, at every 4th solve, counts Krylov steps (GMRES to 1e-9) of the real pair with symmetric helpers:
H = its own symmetric part (one symmetric positive solve of twice the size); T2 = two blocks of a backward step's kind, on the sum and the difference of the two rows; B2 = the two diagonal blocks. Also: the largest ratio of friction between the two times over flows seen, and the carrying's size against the symmetric part"""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, rad, run, step as st
L = []; n_ = [0]
class Counted(rad.Pair):
    def __call__(s, load, val, **k):
        y = super().__call__(load, val, **k); n_[0] += 1
        if n_[0] % 4 == 0 and n_[0] > 8:
            Q = s.Q; x = np.zeros(len(load)); x[s.hold] = val; r = load[s.fr]-s.R@x; H = sp.csr_matrix((Q+Q.T)/2); m = Q.shape[0]//2; I = sp.identity(m); T = sp.bmat([[I, I], [I, -I]])/np.sqrt(2); W = sp.csr_matrix(T@H@T); o = dict(solve=n_[0], n=2*m)
            def go(name, f):
                it = [0]; cb = lambda q: it.__setitem__(0, it[0]+1); z, info = sla.gmres(sla.LinearOperator(Q.shape, lambda v: np.ravel(f(Q@np.ravel(v)))), np.ravel(f(r)), rtol=1e-9, restart=300, maxiter=1, callback=cb, callback_type='pr_norm'); o[name] = it[0]; o[name+'_left'] = float(np.linalg.norm(Q@z-r)/np.linalg.norm(r))
            a = st.factor(H, True); go('H', a); K = sp.csr_matrix(Q-Q.T)/2; v = np.random.default_rng(1).standard_normal(2*m)
            for _ in range(30): u = np.ravel(a(K@v)); v = -np.ravel(a(K@u)); w = np.sqrt(abs(v@(H@v))); v = v/w
            o['skew_over_sym'] = float(np.sqrt(w)); a.free(); b, c = st.factor(W[:m][:, :m], True), st.factor(W[m:][:, m:], True); go('T2', lambda q: T@np.concatenate([np.ravel(b((T@q)[:m])), np.ravel(c((T@q)[m:]))])); b.free(); c.free()
            b, c = st.factor(H[:m][:, :m], True), st.factor(H[m:][:, m:], True); go('B2', lambda q: np.concatenate([np.ravel(b(q[:m])), np.ravel(c(q[m:]))])); b.free(); c.free(); L.append(o); print('HELPERS', json.dumps(o), flush=True)
        return y
rad.Pair = Counted
if __name__ == '__main__': run.main(sys.argv[1:]); json.dump(L, open(sys.argv[5].replace('.json', '_helpers.json'), 'w'))
