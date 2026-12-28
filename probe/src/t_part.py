"""window: shares of nodes and lattice add to one with both slopes; a turn put into nodes and lattice comes back"""
import numpy as np, srun, mform_srf as m, jets, unik as uk
m.OPT['win'] = 1.
for n in ('T4v_p05_gap_p03', 'T1v_free_1'):
    f = m.Form(srun.get(n), 1., np.array([.37, .21]))
    for r in (0, 1):
        g = f.reg[r]; P = np.array(f.sc['room'] if r == 0 else f.sc['bodies'][0]['poly']); rng = np.random.default_rng(3); X = P.min(0)+rng.random((4000, 2))*(P.max(0)-P.min(0)); X = X[f.G.where(X) == r][:400]
        K, D, iW = uk.fill(X, g.nc, *g.tab[:9], *g.tab[9:], f.tz, f.tc, 0); L = dict(jets.window(f, g, K, D, iW, X, 1.)); z = .5; c0 = next(iter(L)); T = L[c0].copy(); x, y = X.T; Q = np.stack([.5*(x*x+y*y), x, y, 1+0*x, 0*x, 1+0*x]); T2 = jets.one(L[c0], Q)
        for (c, k), q in g.keys.items():
            if c != c0 or k[0] in 'wr': continue
            T += K[:, q].T; Y = f.pol(X, f.at[k]); a, b = f.at[k]; w = np.zeros(10); i = jets.MON.index; w[i((0, 0))] = .5*(a*a+b*b); w[i((1, 0))] = z*a; w[i((0, 1))] = z*b; w[i((2, 0))] = w[i((0, 2))] = z*z/2; T2 += jets.one(K[:, q].T, Y@w)
        print(n, 'stuff', r, 'sum-1 %.1e, its slopes %.1e; turn %.1e' % (abs(T[0]-1).max(), abs(T[1:]).max(), abs(T2-Q).max()), 'lattice share', T.shape[1] and '%.2f mean %.2f' % (L[c0][0].max(), L[c0][0].mean()), 'zero share of node shares %.2f' % (K[:, [q for (c, k), q in g.keys.items() if c == c0], 0] == 0).mean(), flush=True)
