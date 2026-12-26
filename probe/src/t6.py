"""Seeds carried by a true incompressible flow; power weights keep each cell's volume. args: flow"""
import numpy as np, sys
from vor import *
flow = sys.argv[1]; lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.; n = 12; L = (n, n); k = 2*np.pi/n; rng = np.random.default_rng(1)
q = np.stack(np.meshgrid(np.arange(n)+.5, np.arange(n)+.5), -1).reshape(-1, 2); X = q+rng.uniform(-.25, .25, q.shape)
def u(x, t):
    if flow == 'shear': return np.c_[np.sin(k*x[:, 1]), 0*x[:, 0]]
    if flow == 'rolls': return np.c_[np.sin(k*x[:, 0])*np.cos(k*x[:, 1]), -np.cos(k*x[:, 0])*np.sin(k*x[:, 1])]
    s = .3*np.sin(.5*t); return np.c_[np.sin(k*(x[:, 0]+s*n/3))*np.cos(k*x[:, 1]), -np.cos(k*(x[:, 0]+s*n/3))*np.sin(k*x[:, 1])]
def info(X, w): 
    G = geom(X, L, 'per', w); M = np.zeros((n*n, 2)); A = G['A'][:, None]; di = G['di'][:, None]; dj = G['r'][:, None]-di
    np.add.at(M, G['i'], A*di/3*(G['c']-G['xi'])); np.add.at(M, G['j'], A*dj/3*(G['c']-G['xj'])); return G, M
def weights(X, w):
    V0 = 1.; w = w-w.mean(); G, M = info(X, w)
    if G['V'].min() <= 1e-3: w = 0*w; G, M = info(X, w)
    for it in range(80):
        R = V0-G['V']; 
        if np.abs(R).max() < 1e-9: break
        N = n*n; Lp = np.zeros((N, N)); c = G['A']/G['r']/2; i, j = G['i'], G['j']; np.add.at(Lp, (i, i), c); np.add.at(Lp, (j, j), c); np.add.at(Lp, (i, j), -c); np.add.at(Lp, (j, i), -c)
        d = np.linalg.lstsq(Lp+1/N, R, rcond=None)[0]; t = 1.; e0 = np.abs(R).max(); lo = min(G['V'].min(), 1.)/2
        while t > 1e-6:
            G1, M1 = info(X, w+t*d)
            if G1['V'].min() > lo and np.linalg.norm(V0-G1['V']) < (1-t/2)*np.linalg.norm(R): break
            t /= 2
        w = w+t*d; G, M = G1, M1
    return w, G, M, it
for _ in range(20): G, M = info(X, None); X = np.mod(X+M/G['V'][:, None], n)
w = np.zeros(n*n); t = 0; dt = .1
for step in range(0, 1201):
    if step in (0, 30, 60, 120, 240, 480, 800, 1200):
        G0 = geom(X, L, 'per'); 
        try: w, G, M, it = weights(X, w); of = np.linalg.norm(M/G['V'][:, None], axis=1)
        except Exception as e: print('weights failed', e); of = np.array([np.nan]); it = -1; w = np.zeros(n*n)
        print(f'{flow} t {t:.0f} turns {t*k/2/np.pi:.1f}: least neighbour distance {G0["r"].min():.3f}; plain cells volume {G0["V"].min():.2f} to {G0["V"].max():.2f}; equal volumes by weights: worst miss {np.abs(G["V"]-1).max():.1e} ({it} passes), seed to its cell centre median {np.median(of):.2f} max {of.max():.2f}, seeds outside their cell {(G["di"] < 0).sum()+(G["r"]-G["di"] < 0).sum()} faces', flush=True)
    a = u(X, t); b = u(X+dt/2*a, t+dt/2); c = u(X+dt/2*b, t+dt/2); d = u(X+dt*c, t+dt); X = np.mod(X+dt/6*(a+2*b+2*c+d), n); t += dt
    if lam: w, G, M, it = weights(X, w); X = np.mod(X+lam*dt*M/G['V'][:, None], n)
