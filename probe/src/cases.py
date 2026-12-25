"""Cases for the solid step. Usage: cases.py CASE key=val ...   One printed line a run; errors against the run with the finest step."""
import sys, time, json, warnings
import numpy as np
from sol import Mesh, Body
warnings.filterwarnings('ignore')
A = dict(dim=2, sch='C2', ratio=1., K=10., K1=0., e=.3, h='.1', T=4., ref=8, frame=1, mean=0, tol=0., f32=0, start='0', accel=0, tan='spd',
         damp=1., maxp=60, v=1., spin=1., nx=2, ny=2, inner=0.)

def make(case, p):
    dt = np.float32 if p['f32'] else np.float64; dim = p['dim']; a = None; z = []; K = float(p['K'])
    if case in ('joint', 'grade'):
        ax = [np.linspace(0, 2.5, 5 * p['nx'] // 2 + 1) if p['nx'] % 2 == 0 else np.array([0, 1, 1.5, 2.5]), np.linspace(0, 1, p['ny'] + 1)]
        if dim == 3: ax.append(np.array([0, .8]))
        c0 = 1.25
        a = (lambda c: 1. if abs(c[0] - c0) < .25 else p['ratio']) if case == 'joint' else (lambda c: p['ratio']**(c[0] / 2.5))
    elif case in ('rod', 'spinrod'):
        ax = [np.linspace(0, 2, p['nx'] + 1), np.array([0, .1])] + ([np.array([0, .07])] if dim == 3 else [])
    else:
        ax = [np.linspace(0, 1, p['nx'] + 1), np.linspace(0, .8, p['ny'] + 1)] + ([np.linspace(0, .6, 2)] if dim == 3 else [])
    m = Mesh(ax, a=a, K=K, K1=p['K1'], dt=dt)
    b = Body(m, p['e'], scheme=p['sch'], frame=bool(p['frame']), mean=bool(p['mean']), tol=p['tol'] or (3e-6 if p['f32'] else 1e-12), maxp=p['maxp'],
             start=p['start'], accel=p['accel'], tangent=p['tan'], damp=p['damp'], inner=p['inner'])
    X = m.X; v, w = p['v'], p['spin']; u = np.zeros_like(X)
    if case == 'joint':                     # the two parts turn against each other as rigid pieces, joined through the soft middle
        s = np.clip(X[:, 0] / .25, -1, 1); xc = .75 * np.sign(X[:, 0]) * (np.abs(X[:, 0]) >= .25)
        ax_ = np.abs(X[:, 0]); u[:, 0] = -v * s * X[:, 1]; u[:, 1] = v * np.where(ax_ > .25, ax_ - .125, 2 * ax_**2)
        if dim == 3: u[:, 2] = .5 * v * X[:, 0]
    elif case == 'grade': u[:, 1] = v * X[:, 0]**2; u[:, 0] = -2 * v * X[:, 0] * X[:, 1]
    elif case in ('rod', 'spinrod'):
        u[:, 1] = v * X[:, 0]**2; u[:, 0] = -2 * v * X[:, 0] * X[:, 1]
        if dim == 3: u[:, 2] = .6 * v * X[:, 0]**2; u[:, 0] += -1.2 * v * X[:, 0] * X[:, 2]
    elif case == 'block': u[:, 0] = -v * X[:, 0]; u[:, 1] = .3 * v * X[:, 0] * X[:, 1]
    W = np.array([.3 * w, .1 * w, w]) if dim == 3 else np.array([0, 0, w])
    X3 = np.concatenate([X, np.zeros((len(X), 3 - dim))], 1); u = u + np.cross(W, X3)[:, :dim]
    b.set_vel(u); return b

def run(case, p, h):
    b = make(case, p); n = int(round(p['T'] / h)); E0 = E = b.energy(); L0 = b.Lw(); up = -1.; ps = []; bad = 0; last = 0; res = 0.; lo = E0
    for i in range(n):
        ok = b.step(h); ps.append(b.passes); bad += not ok
        if not np.isfinite(b.y).all(): last = i + 1; E = np.nan; break
        En = b.energy(); up = max(up, (En - E) / E0); E = En; lo = min(lo, E); res = max(res, b.res)
        last = i + 1
    x = b.world(); fin = b.parts() if np.isfinite(b.y).all() else (np.nan,) * 3
    return dict(h=h, n=last, of=n, E=E / E0, turn=fin[0] / E0, el=fin[2] / E0, up=up, dL=float(np.abs(b.Lw() - L0).max() / max(np.abs(L0).max(), 1e-30)), pmean=float(np.mean(ps)), pmax=max(ps), bad=bad, res=res, jmin=b.jmin), x

if __name__ == '__main__':
    case = sys.argv[1]; groups = ' '.join(sys.argv[2:]).split(' / ')      # several settings: separated by ' / '
    base = dict(A)
    def rd(p, s):
        for kv in s.split():
            k, q = kv.split('='); p[k] = type(A[k])(q) if not isinstance(A[k], str) else q
        return p
    rd(base, groups[0])
    for g in (groups[1:] or ['']):
        p = rd(dict(base), g); hs = [float(x) for x in p['h'].split(',')]; out = []; t0 = time.time()
        for h in hs + ([min(hs) / p['ref']] if p['ref'] else []): out.append(run(case, p, h))
        xr = out[-1][1]; m = make(case, p).me; nm = np.sqrt(m.m)
        for o, x in out:
            dx = x - xr; o['err'] = float(np.sqrt(abs(np.sum(dx * (m.M @ dx))))) / nm
            print(case, g or groups[0], '|', ' '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in o.items()), flush=True)
        print('#', f'{time.time() - t0:.0f}s', flush=True)
