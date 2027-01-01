"""touch.py POINT GAP DT how=plain|ld : one step of meet-off's discs standing at GAP, pushed together; how the trials settle and what each solve leaves (of the load; of |A||x|).
ld: the remainder of each refinement is taken in long double"""
import sys, json, numpy as np, form as fo, scene10 as sc, rad, step as st, scipy.sparse as sp
P, gap, dt, how = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; d = sc.load('meet-off'); rho = d['rho'][P]
F = fo.Form(d['room'], d['bodies'], rho, d['mu'], mass=sc.mass(d, rho), **(dict(n=64) if P == 'HARD' else {}))
def ldres(A, x, b):
    v = A.data.astype(np.longdouble)*x.astype(np.longdouble)[A.indices]; c = np.concatenate([[0], np.cumsum(v)]) if 0 else None; r = np.add.reduceat(v, np.minimum(A.indptr[:-1], len(v)-1)); r[np.diff(A.indptr) == 0] = 0; return b.astype(np.longdouble)-r
class Pair(rad.Pair):
    def __call__(s, load, val, most=6):
        x = np.zeros(len(load)); x[s.hold] = val; L = load[s.fr]-s.R@x; big = np.linalg.norm(L); y = np.zeros(len(L)); e = []; mv = []; r = L.copy(); z = np.zeros(len(L), np.longdouble)
        for k in range(most+1):
            dy = np.ravel(s.s.solve(s.Q, np.asarray(r, float))); y = y+dy; z = z+dy; r = ldres(s.Q, z, L) if how == 'ld' else L-s.Q@y; e.append(float(np.linalg.norm(np.asarray(r, float))/big)); mv.append(float(np.linalg.norm(dy)/np.linalg.norm(y)))
            if how == 'ld' and e[-1] < 1e-14: break
        q = np.linalg.norm(abs(s.Q)@abs(y)+abs(L)); print('   leaves', ' '.join('%.0e' % v for v in e), '| moves', ' '.join('%.0e' % v for v in mv), '| of |A||x| %.0e' % (e[-1]*big/q), flush=True)
        x[s.fr] = np.asarray(z if how == 'ld' else y, float); return x, (s.A@x-load)[s.hold], e[0], e[-1]
rad.Pair = Pair; q0 = np.array(d['q0'], float); n = q0[1, :2]-q0[0, :2]; n /= np.linalg.norm(n); R = [b['R'] for b in d['bodies']]; q0[1, :2] = q0[0, :2]+n*(sum(R)+gap); pm = sc.push_mean(d, rho)
m = rad.March(F, q0, push_mean=lambda a, b: pm(a+.1, b+.1), free=range(2)); step0 = m.step; pr = [None]
def step(h, q, line=None):
    o = step0(h, q, line); print('trial gap %.6e mid' % st.gaps(F, q)[0], ' '.join('%.10f' % v for v in o['mid']), 'change %.0e' % o['change'][-1], flush=True); return o
m.step = step
for k in range(int(sys.argv[5]) if len(sys.argv) > 5 else 1): h = m.advance(dt); print('STEP', h['trials'], h['gap'], h['book1'], flush=True)
