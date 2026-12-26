"""Seeds stirred through neighbour changes: energy, force (slope) and flow at +-d from each change. args: n form a nevents"""
import numpy as np, sys
from vor import *
n, form, a, ne = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(3); L = (n, n); k = 2*np.pi/n
q = np.stack(np.meshgrid(np.arange(n)+.5, np.arange(n)+.5), -1).reshape(-1, 2); X0 = q+rng.uniform(-.3, .3, q.shape)
wf = lambda x: np.c_[np.sin(k*x[:, 0])*np.cos(k*x[:, 1]), -np.cos(k*x[:, 0])*np.sin(k*x[:, 1])]
k2 = 2*np.pi/8
D = np.c_[np.sin(k2*(X0[:, 1]+.7*X0[:, 0])), -.7*np.sin(k2*(X0[:, 1]+.7*X0[:, 0]))]+.5*np.c_[np.cos(k2*X0[:, 1]), np.sin(k2*X0[:, 0])]
if form.endswith('R'): form = form[:-1]; D = 0*D+[.6, .37]; rigid = 1
else: rigid = 0
pos = lambda s: X0+s*D
def pairs(s): return geom(pos(s), L, 'per')['pairs']
def f(s):
    # rigid control: field carried too
    g = (lambda x: wf(x-s*D[0])) if rigid else wf
    r = energy(form, pos(s), L, g, a); v = r[1]; G = r[2]
    if form in ('F3', 'F5', 'F5s'):
        u = v; v = np.zeros((n*n, 2)); d1 = (G['c']-G['xi']); d2 = G['c']-G['xj']
        for b in (0, 1): np.add.at(v[:, b], G['i'], G['A']*u*d1[:, b]); np.add.at(v[:, b], G['j'], -G['A']*u*d2[:, b])
        v /= G['V'][:, None]
    return r[0]/(max(a, 2*k*k)*n*n/4), v
S = np.linspace(0, .5, 129 if n < 16 else 257); ps = [pairs(s) for s in S]; ev = []
for l, r, pl, pr in zip(S, S[1:], ps, ps[1:]):
    if len(ev) >= ne and not rigid: break
    if pl == pr: continue
    while r-l > 1e-14:
        c = (l+r)/2; pc = pairs(c)
        if c in (l, r): break
        if pc == pl: l = c
        else: r = c
    ev.append((l+r)/2)
Es = np.array([f(s)[0] for s in np.linspace(0, .5, 65)]); sl = np.sqrt(np.mean((np.diff(Es)*128)**2))
print(f'n {n} {form} rigid {rigid} a {a} events {len(ev)}  E mean {Es.mean():.4e} spread {np.ptp(Es):.2e} typical slope {sl:.3e}  (unit: kinetic energy of the old flow, dense)')
if rigid: ev = [.1234, .3321]
out = []
for s in ev:
    J = []; Jv = []
    for d in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        e1, v1 = f(s+d); e0, v0 = f(s-d); J.append(abs(e1-e0)); Jv.append(np.abs(v1-v0).max())
    d = 1e-4 if form != 'T' else 1e-4; e = [f(s+t*d)[0] for t in (-2, -1, -1e-4, 1e-4, 1, 2)]
    F0 = (3*e[2]-4*e[1]+e[0])/(2*d); F1 = (-3*e[3]+4*e[4]-e[5])/(2*d); out.append([*J, *Jv, abs(F1-F0)/max(sl, 1e-30)])
out = np.array(out); np.set_printoptions(precision=1, linewidth=170)
print(' |dE| at 1e-2..1e-6: median', np.median(out[:, :5], 0), 'max', out[:, :5].max(0)); print(' |dv|              : median', np.median(out[:, 5:10], 0), 'max', out[:, 5:10].max(0))
ok = out[:, 10]; print(' slopes of E on the two sides differ by more than 1e-3 of the typical slope at', (ok > 1e-3).sum(), 'of', len(ok)); print(' force step at a change / typical slope: median %.3f max %.3f' % (np.median(out[:, 10]), out[:, 10].max()))
