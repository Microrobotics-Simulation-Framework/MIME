"""1-D check: a face-fitted plain reference with its own error, for the soft-end refinement table."""
import numpy as np
from numpy.polynomial.legendre import leggauss
Lx, xa, xb, rf, rs, eta, dt = 3.0, 1.013, 2.207, 1.0, 2.0, 1.0, 0.1

def fitted(ncell, eps_list):
    nodes = np.linspace(0, Lx, ncell + 1)
    for xf in (xa, xb): nodes[np.argmin(np.abs(nodes - xf))] = xf
    g, gw = leggauss(4); n = ncell - 1
    M = np.zeros((n, n)); V = np.zeros((n, n)); K = np.zeros((n, n)); r = np.zeros(n); bm = np.zeros(n)
    for e in range(ncell):
        a, b = nodes[e], nodes[e + 1]; he = b - a
        x = (a + b) / 2 + he / 2 * g; wq = he / 2 * gw
        inb = xa < (a + b) / 2 < xb; rho = rs if inb else rf
        f = (1 + 3 * np.sin(2 * np.pi * x / Lx)) if inb else 0.5 + 0 * x
        ph = [1 - (x - a) / he, (x - a) / he]; dph = [-1 / he, 1 / he]
        for i in (0, 1):
            I = e + i - 1
            if not 0 <= I < n: continue
            r[I] += (wq * dt * f * ph[i]).sum()
            if inb: bm[I] += (wq * ph[i]).sum() / (xb - xa)
            for j in (0, 1):
                J = e + j - 1
                if not 0 <= J < n: continue
                M[I, J] += (wq * rho * ph[i] * ph[j]).sum()
                if inb: K[I, J] += dt * dt * dph[i] * dph[j] * he
                else: V[I, J] += dt * eta * dph[i] * dph[j] * he
    return {eps: bm @ np.linalg.solve(M + V + K / eps, r) for eps in eps_list}

EPS = (1.0, 1e-2)
tab = {nc: fitted(nc, EPS) for nc in (200, 400, 800, 1600, 3200)}
for e in EPS:
    print(f"eps {e:.0e}  fitted plain form: " + "  ".join(f"N {nc}: {tab[nc][e]:.12f}" for nc in tab))
    rich = tab[3200][e] + (tab[3200][e] - tab[1600][e]) / 3
    print(f"eps {e:.0e}  extrapolated {rich:.12f}   (3200 against 1600: {tab[3200][e] / tab[1600][e] - 1:+.2e}; 1600 against 800: {tab[1600][e] / tab[800][e] - 1:+.2e})")
