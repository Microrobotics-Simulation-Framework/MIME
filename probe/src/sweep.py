"""sweep.py mode rule H D rat a poses [events]: exact one-step flow, disc shifted over one cell and turned; force error, condition, jump at every switch event"""
import sys, json, time, resource, os
from two import *
m, ru, H, D, rat, a, n = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:7]), int(sys.argv[7]); ev = int(sys.argv[8]) if len(sys.argv) > 8 else 8; lev = H / .5
s = Two(H=H, D=D, mode=m, rule=ru, rat=rat, h0=.25 if a == 0 else .02, g=.4 if a == 0 else .5, Href=.5); t0 = time.time()
P = lambda z: np.array([5.9 + H * z, 6.05 + .577 * H * z, .7 * z]); e, C, N, J, on0, z0 = [], [], [], [], None, 0.
f = lambda z: (lambda q, F: 100 * (q / F - 1))(*onestep(s, P(z), a, .3)); ex = exact(a, s.R)[1]
for k in range(n + 1):
    z = k / n; q, F, x, A, fr, act = onestep(s, P(z), a, .3, True); hi, lo = cond(A[fr][:, fr]); e.append(100 * (q / F - 1)); C.append(hi / lo if lo > 0 else np.inf); N.append(len(fr)); on = s.alive(P(z))
    if k and (on != on0).any() and len(J) < ev:
        l, h = z0, z
        while h - l > 1e-9:
            c = (l + h) / 2
            if (s.alive(P(c)) == on0).all(): l = c
            else: h = c
        g = [f(v) for v in (l - 1e-6, l, h, h + 1e-6)]; J.append((l, abs(g[2] - g[1]), abs(g[1] - g[0]), int((s.alive(P(h)) != s.alive(P(l))).sum())))
    on0, z0 = on, z
e = np.array(e); d = np.diff(e); r = dict(mode=m, rule=ru, H=H, D=D, rat=rat, a=a, poses=n, unknowns=[min(N), max(N)], err_worst=abs(e).max(), err_mean=e.mean(), err_min=e.min(), step_max=abs(d).max(), second=abs(np.diff(d)).max(), cond_max=max(C), cond_med=float(np.median(C)),
         events=len(J), jump_max=max([j[1] for j in J], default=0.), beside=max([j[2] for j in J], default=0.), J=J, sec=time.time() - t0, gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
print({k: v for k, v in r.items() if k != 'J'}, flush=True); os.makedirs('out', exist_ok=True); json.dump({k: (np.asarray(v).tolist() if not isinstance(v, str) else v) for k, v in r.items()}, open('out/%s-%s-%g-%g-%g-%g.json' % (m, ru, H, D, rat, a), 'w'))
