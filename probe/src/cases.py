"""cases: python cases.py OUT.json key=value ..."""
import sys, json, time, numpy as np, one2, solid as So
def flow(c, R, V, W, Om, E, wide, Bn=0., asp=1.):
    def psi(x): r = x - c; d = np.maximum(np.hypot(r[:, 0], r[:, 1] / asp) - R, 0); q = np.clip(d / wide, 0, 1); return (1 - q ** 3 * (10 - 15 * q + 6 * q * q)) * (V * r[:, 1] - W * r[:, 0] - .5 * Om * (r ** 2).sum(1) + E * r[:, 0] * r[:, 1] + Bn * r[:, 0] ** 3 / 3)
    def start(x, e=1e-5): a, b = np.array([e, 0]), np.array([0, e]); return np.stack([(psi(x + b) - psi(x - b)) / 2 / e, -(psi(x + a) - psi(x - a)) / 2 / e], 1)
    return start
D = dict(case='S', h=1., H=1., dt=.04, steps=0, T=2., mu=.05, rho_s=1., nu=.3, G=10., soft=1., factor=1, over=1, both=0, budget=3000., snap=.4, ox=0., oy=0., part=.75, rigid=1, law='maj', spin=1, asp=1., Bn=0., ratio=1., band=.5, vb=1, ring=0., tie=0)
def build(p):
    if p['case'] == 'T': R, c, box, o, q = 6., np.array([-1., -.5]), (28., 26.), np.array([-14., -13.]), (2., 1., .3, .4, 5.)
    else: R, c, box, o, q = 3., np.array([-1.3, -.6]), (14., 13.), np.array([-7., -6.5]), (1., .5, .5, .2, 2.5)
    q = tuple(p.get(k, z) for k, z in zip(('V', 'W', 'Om', 'E', 'wide'), q)); c = c + np.array([p['ox'], p['oy']]); X, T, b = So.disc(R, p['H']); X = X * np.array([1., p['asp']]); one2.Fluid.tie = int(p['tie']); fac = (lambda x: 1. if abs(x[0]) < p['band'] else p['ratio']) if p['ratio'] != 1 else None; lam = p['lam'] if 'lam' in p else 2 * p['G'] * p['nu'] / (1 - 2 * p['nu'])
    return one2.Run(X, T, b, c - o, box, p['h'], p['dt'], 1., p['mu'], p['rho_s'], p['G'], lam, p['soft'], flow(c, R, *q, p['Bn'], p['asp']), bool(p['factor']), bool(p['over']), bool(p['both']), o, p['part'], int(p['rigid']), p['law'], bool(p['spin']), fac, int(p['vb']), p['ring']), c, R, box, o
def samples(X, T, R):
    q = np.concatenate([[(0., 0.)]] + [r * R * np.stack([np.cos(t), np.sin(t)], 1) for r in (.2, .4, .6, .8, .92) for t in [np.arange(24) * np.pi / 12 + r]]); E, L = [], []; M = np.concatenate([X[T].transpose(0, 2, 1), np.ones((len(T), 1, 3))], 1)
    for p in q: l = np.linalg.solve(M, np.tile(np.r_[p, 1.][None, :, None], (len(T), 1, 1)))[:, :, 0]; k = np.argmax(l.min(1)); E.append(k); L.append(l[k])
    return np.array(E), np.array(L)
def field(r, P):
    """velocity at places (box frame): fluid on the region of the last solve, solid elsewhere"""
    import reg; m, f = r.fold, r.f; o = reg.at(P, m.P, m.S, m.cell, f.loc(r.u), m.P, np.ones(len(m.P)), m.ptr, m.nx, m.ny, m.h, 0); Q = r.xold[r.S.T]
    for i, x in enumerate(P):
        d1, d2, dx = Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0], x - Q[:, 0]; D_ = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; a = (dx[:, 0] * d2[:, 1] - dx[:, 1] * d2[:, 0]) / D_; b = (d1[:, 0] * dx[:, 1] - d1[:, 1] * dx[:, 0]) / D_; z = np.minimum(np.minimum(a, b), 1 - a - b); k = np.argmax(z)
        if z[k] > 0: o[i] = np.array([1 - a[k] - b[k], a[k], b[k]]) @ r.vn.reshape(-1, 2)[r.S.T[k]]
    return o
def main(p):
    t0 = time.time(); r, c, R, box, o = build(p); v0 = r.v.copy(); n = int(p['steps']) or int(round(p['T'] / p['dt'])); e, l = samples(r.S.X, r.S.T, R); gr = np.stack(np.meshgrid(*[(np.arange(24) + .5) / 24 * b for b in box], indexing='ij'), -1).reshape(-1, 2); sn = []; stop = 'end'
    for i in range(n):
        r.xold = r.x()
        try: r.step()
        except Exception as ex: stop = repr(ex)[:200]; break
        if abs(r.t / p['snap'] - round(r.t / p['snap'])) < 1e-6: g = lambda z: np.round(z, 9).tolist(); sn.append(dict(t=r.t, u=g(np.einsum('qa,qad->qd', l, r.vn.reshape(-1, 2)[r.S.T[e]])), x=g(np.einsum('qa,qad->qd', l, r.x()[r.S.T[e]]) + o), w=g(field(r, gr))))
        if time.time() - t0 > p['budget']: stop = 'budget'; break
    L = r.log; return dict(p=p, stop=stop, steps=len(L), E0=r.E0, pscale=float(max(np.hypot(*(r.S.gauge[:, :2].T @ v0)), .1 * np.sqrt(r.S.mass * (v0 @ (r.S.M @ v0))))), seconds=time.time() - t0, nodes=r.S.N, face=len(r.S.bnd), log={k: [q[k] for q in L] for k in (L[0] if L else {})}, snaps=sn, final=dict(x=r.x().tolist() if r.S.N < 600 else None, v=r.v.tolist() if r.S.N < 600 else None, area0=float(r.S.A.sum())))
def show(o):
    g = {k: np.array(v) for k, v in o['log'].items()}; E0 = o['E0']; E = np.r_[E0, g['E']]; q = o['p']
    return ' '.join(f'{k}={q[k]:g}' if not isinstance(q[k], str) else q[k] for k in ('case', 'asp', 'ratio', 'tie', 'ring', 'h', 'H', 'dt', 'mu', 'rho_s', 'nu', 'soft', 'law')) + f" | {o['steps']} {o['stop']} {o['seconds']:.0f}s | E/E0 {E[-1] / E0:.5f} rise {np.diff(E).max() / E0:+.1e} up {(np.diff(E) > 1e-12 * E0).sum()} | led {abs(g['led']).max() / E0:.0e} tr {abs(g['tr']).max() / E0:.0e} ca {abs(g['carry']).max() / E0:.0e} cover {abs(g['cover']).max():.0e} | min fit {g['fit'].min() / E0:+.1e} sum {g['fit'].sum() / E0:.2e} gap {g['gap'].min() / E0:+.1e} sum {g['gap'].sum() / E0:.1e} gapc {g['gapc'].min() / E0:+.1e} {g['gapc'].sum() / E0:.1e} qs {g['qs'].sum() / E0:.1e} | mom tr {np.hypot(*g['dtr'].sum(0)) / o['pscale']:.1e} ca {np.hypot(*g['dca'].sum(0)) / o['pscale']:.1e} both {np.hypot(*(g['dtr'] + g['dca']).sum(0)) / o['pscale']:.1e} | area {g['area'][-1] / o['final']['area0'] - 1:+.1e} | it {g['it'].max()} res {g['res'].max():.0e} J {g['Jmin'].min():.2f} {g['Jmax'].max():.2f} y {g['ymax'][-1]:.1e} poly {g['npoly'].max()} lerr {g['lerr'].max():.0e} {g['terr'].max():.0e}"
if __name__ == '__main__':
    p = dict(D)
    for a in sys.argv[2:]: k, v = a.split('='); p[k] = v if k in ('case', 'law') else float(v)
    o = main(p); json.dump(o, open(sys.argv[1], 'w')) if sys.argv[1] != '-' else None; print(show(o), flush=True)
