"""rotation and stretch put into every node's jet: the outline's motion must give it back exactly"""
import numpy as np, mscene as ms, mform_srf as m, srun
for n in ('T4v_p05_gap_p03', 'disc_60_g0.05', 'T7v_bent_free', 'C2_corner'):
    f = m.Form(srun.get(n), 1., np.array([.37, .21])); z = .5
    for nm, H in (('turn', (1, 0, 1)), ('stretch', (0, 1, 0))):
        e = 0
        for k, M in f.map.items():
            X = f.at[k]; c = {}
            for key, x in f.mas.items():
                b = f.col[key]; h = np.array(H, float); g = np.array([h[0]*x[0]+h[1]*x[1], h[1]*x[0]+h[2]*x[1]]); c.update(zip(range(b, b+6), [.5*(g@x), z*g[0], z*g[1], z*z*h[0], z*z*h[1], z*z*h[2]]))
            if any(j not in c for cols, _ in M for j in cols): continue
            v = sum(A@np.array([c[j] for j in cols]) for cols, A in M); h = np.array(H, float); g = np.array([h[0]*X[0]+h[1]*X[1], h[1]*X[0]+h[2]*X[1]]); w = np.zeros(10); q = m.jets.MON.index; w[q((0, 0))] = .5*(g@X); w[q((1, 0))] = z*g[0]; w[q((0, 1))] = z*g[1]; w[q((2, 0))] = z*z*h[0]/2; w[q((1, 1))] = z*z*h[1]; w[q((0, 2))] = z*z*h[2]/2; e = max(e, abs(v-w).max())
        print(n, nm, 'error %.1e' % e, 'nodes', len(f.mas), 'helpers', len(f.at), flush=True)
