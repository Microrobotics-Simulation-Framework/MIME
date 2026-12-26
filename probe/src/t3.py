"""Known smooth flow with force, periodic: errors. args: form ahat seeds(jit|lloyd)"""
import numpy as np, sys
from vor import *
form, ah, kind = sys.argv[1], float(sys.argv[2]), sys.argv[3]; old = None
for n in (8, 16, 24, 32):
    L = (n, n); k = 2*np.pi/n; a = ah*k*k; er = []
    for seed in (1, 2):
        rng = np.random.default_rng(seed); q = np.stack(np.meshgrid(np.arange(n)+.5, np.arange(n)+.5), -1).reshape(-1, 2); X = q+rng.uniform(-.3, .3, q.shape)
        if kind == 'lloyd':
            for _ in range(30):
                G = geom(X, L, 'per'); M = np.zeros((n*n, 2)); A = G['A'][:, None]; di = G['di'][:, None]; dj = G['r'][:, None]-di
                np.add.at(M, G['i'], A*di/3*(G['c']-G['xi'])); np.add.at(M, G['j'], A*dj/3*(G['c']-G['xj'])); X = np.mod(X+M/G['V'][:, None], n)
        ph = .3
        uf = lambda x: np.c_[np.sin(k*x[:, 0]+ph)*np.cos(k*x[:, 1]), -np.cos(k*x[:, 0]+ph)*np.sin(k*x[:, 1])]
        pf = lambda x: k*np.sin(k*x[:, 0])*np.sin(k*x[:, 1]+.4)
        gp = lambda x: k*k*np.c_[np.cos(k*x[:, 0])*np.sin(k*x[:, 1]+.4), np.sin(k*x[:, 0])*np.cos(k*x[:, 1]+.4)]
        W = lambda x: ((a+2*k*k)*uf(x)+(1+ah)*gp(x))/a      # old flow that makes uf the answer
        E, v, G, B, K, m, p = energy(form, X, L, W, a); ex = (uf(G['c'])*G['n']).sum(1) if form in ('F3', 'F5', 'F5s') else uf(X).ravel(); v = v.ravel()
        if form == 'T': continue
        ev = np.sqrt((m*(v-ex)**2).sum()/(m*ex**2).sum()); pp = -p; px = (1+ah)*pf(X); s = 1
        pp = pp-pp@G['V']/n/n; px = px-px@G['V']/n/n; ep = min(np.sqrt((G['V']*(s*pp-px)**2).sum()/(G['V']*px**2).sum()) for s in (1, -1)); er.append((ev, ep))
    er = np.mean(er, 0); print(form, 'ahat', ah, kind, 'n', n, 'velocity error %.4f pressure %.4f' % tuple(er), '' if old is None else 'orders %.2f %.2f' % tuple(np.log(old[0]/er)/np.log(n/old[1]))); old = (er, n)
