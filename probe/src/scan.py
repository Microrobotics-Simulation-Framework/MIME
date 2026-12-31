"""jumps: the body (patch and all) moved over a little more than one room cell in small steps; the force against a smooth curve through its neighbours"""
import sys, numpy as np
from fade import *
n, q, drop, m = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); h = 1 / n; F = np.array([1., .5, -.7]); f = []; U = []; H = []
s = np.linspace(-.1, .5, m) * h * 1.0
for t in s:
    off = np.array([.03, .02, -.04]) + t * np.array([1, .37, .21]); S, x, fo, o, K, told = run(n, .15, off=off, L=1.6, b=1., c=.5, q=q, drop=drop, cond=False, its=False, tell=False, err=False); f.append(fo); H.append(o['roomdof'])
f = np.array(f); e = np.linalg.norm(f - F, axis=1) / np.linalg.norm(F); d = (f[4:] - 4 * f[3:-1] + 6 * f[2:-2] - 4 * f[1:-3] + f[:-4]) / 16
print(f"scan n {n} q {q} drop {drop:.0e} {m} places, step {(s[1]-s[0])/h:.4f} cells: force err {e.min():.2e} to {e.max():.2e}; roughness (4th difference/16, of the force) {np.linalg.norm(d,axis=1).max()/np.linalg.norm(F):.1e}; largest step to step {np.linalg.norm(np.diff(f,axis=0),axis=1).max()/np.linalg.norm(F):.1e}; room numbers {min(H)} to {max(H)}")
print("n  places", ' '.join(f"{v:.3e}" for v in e))
