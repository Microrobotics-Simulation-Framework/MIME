"""cond.py SCENE at=.5: condition (own scale for every function) and conjugate-gradient steps (to 1e-10) of the step's symmetric solve: on/off rule against the smooth rule"""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, sc, jm, time
def main(a):
    o = dict(v.split('=') for v in a[1:]); at = float(o.pop('at', .5)); dt = float(o.pop('dt', .05)); L = [float(v) for v in o.pop('ridge', '0,1e-6,1e-8,1e-10').split(',')]; d = sc.load(a[0])
    for g in L:
        s, p, r, _ = sc.form(d, dict(o)); G = jm.Go(s, dt, p, r, g); G.run(at - dt); P = G.prep(G.st); f = G.set(P['d']); A = (P['M1'] + dt * P['K1'])[f][:, f]; q = A.diagonal()**-.5; B = sp.diags(q) @ A @ sp.diags(q); w = np.linalg.eigvalsh(B.toarray()); b = q * np.random.default_rng(1).normal(size=len(f)); b2 = q * -np.ravel((P['M1'] + dt * P['K1'])[f][:, G.o] @ P['q1']); it = []
        for v in (b, b2): n = [0]; sla.cg(B, v, rtol=1e-10, maxiter=60000, callback=lambda x: n.__setitem__(0, n[0] + 1)); it.append(n[0])
        print(a, 'ridge %g' % g, 'n', len(f), 'eig %.2e .. %.2f' % (w[0], w[-1]), 'cond %.1e' % (w[-1] / w[0]), 'cg steps random %d, real load %d' % tuple(it), flush=True)
main(sys.argv[1:])
