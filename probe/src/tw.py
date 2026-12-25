import sys, time, json, numpy as np, form, solve, bench_cases as bc
np.set_printoptions(precision=6, linewidth=170)
def twists(p):
    c, g = p.case, p.g; M = list(c['motions'].values()); U = np.zeros((p.nl, len(M)))
    for k, (V, O) in enumerate(M): U[:2, k] = g.rot(np.array(V, float)); U[2, k] = O
    if 'side_velocity' in c: U[3 * g.nb:, :] = g.rot(np.array(c['side_velocity']))[:, None]
    return U
def world(p, F):
    """forces in world axes: per body (3, m)"""
    g = p.g; return [np.vstack([g.unrot(F[3 * b:3 * b + 2].T).T, F[3 * b + 2:3 * b + 3]]) for b in range(g.nb)]
def go(cid, off, route='saddle', h=1.0, show=True, r=1e6, **kw):
    t = time.time(); c = bc.CASES[cid]; ox, oy, a = bc.lattice(cid, off); p = form.Problem(c, h, (ox, oy, a), **kw); t1 = time.time(); U = twists(p)
    s, m, i = solve.saddle(p, U) if route == 'saddle' else solve.prox(p, U, r=r, accel=route == 'cg'); R = world(p, p.forces(s, m, U)); i.pop('hist', 0)
    if show:
        ax = np.array(c.get('axes', ((1, 0), (0, 1)))); print(cid, off, route, kw, f"nq {p.nq} ns {len(p.kS)} m {len(p.kC)} t {t1-t:.0f}+{time.time()-t1:.0f}", {k: (float(f'{v:.2g}')) for k, v in i.items()}); print(np.vstack([np.vstack([ax @ q[:2], q[2:]]) for q in R]), flush=True)
    return p, s, m, U, R, i
if 0:
    for a in sys.argv[1:]:
        cid, off, *kw = a.split(','); go(cid, int(off) if off.isdigit() else off, **{k.split('=')[0]: (k.split('=')[1] if k[:4] in ('rows', 'rout') else (int if k[:2] == 'ng' else float)(k.split('=')[1])) for k in kw})
