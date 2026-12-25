"""python cost.py OUT SCENE JOB ...: a job is key=value,... One record a solve, added to OUT (json lines).
Keys: q (all of rho 6.4, gamma 2, kappa 8 over q), b (beta), or rho, gamma, kappa; edge, face, film, blind=1 (only the ball is given to the placement), old=1 (the
older code's placement); drv=THETA (solve, split the leaves with that share of the indicator, again) its, wmax, tmax (seconds for the whole program); tree=FILE start from a saved tree."""
import gc, json, resource, sys, time
import numpy as np
import cases, draft3, rule3 as R
from graph import Graph
from levels import Solver
from more import Sys2, graph_cg
from union import URig, UDisc
from disc import lattice_eval, FACEN

T0 = time.time()
ORG, N0, H0 = np.array([-8.] * 3), 16, 1.0
MARK = [dict(rho=.8, gamma=.25, kappa=1., beta=1.), dict(rho=1.6, gamma=.5, kappa=2., beta=1.), dict(rho=.8, gamma=1., kappa=4., beta=1., edge=.25), dict(rho=1.6, gamma=2., kappa=8., beta=1., edge=.125)]


class Rig(URig):
    """keeps the cuts of cells and faces that come back in the next tree"""

    def set(s, S):
        s.L = len(S)
        s.S = [set(map(tuple, a.tolist())) for a in S]

    def vol_quad(s, x0, h):
        k = (h,) + tuple(np.round((x0 - s.org) * 2**30).astype(np.int64).tolist())
        if k not in s.vq:
            s.vq[k] = super().vol_quad(x0, h)
        q = s.vq[k]
        return None if q is None else tuple(None if a is None else a for a in q)


def solve(rig, S):
    rig.set(S)
    dc = UDisc(rig)
    dc.assemble()
    sv = Solver(dc, log=lambda *x: None)
    Sy = Sys2(sv)
    g = Graph(dc, Sy.B)
    U, p, H = graph_cg(Sy, dc.F, dc.G, g, 'back', limit=60, settled=True)
    E, Q = dc.D0 + H[-1]['E'], dc.D0 + H[-1]['R']
    sv.lv, sv.P, sv.patch = sv.lv[:1], [], []
    h = H[-1]
    i = next((k for k, z in enumerate(H) if z['whole'] < 1e-8 and z['rows'] < 1e-10), None)
    return dc, U, E, dict(unknowns=dc.n, wet=len(dc.leaves), closure=dc.closure, open=int(rig.stat['open']), steps=i, run=len(H) - 1, whole=h['whole'], rows=h['rows'], sets=int(g.nsets),
                          reads=float(np.linalg.norm(E - Q) / np.linalg.norm(E)), R=E.tolist(), bytes=sv.stats and None)


def indicator(dc, U, E):
    """jump of the velocity gradient over the faces between leaves, every motion over its own drag: a number a leaf"""
    r, nm = dc.rig, U.shape[1]
    e = np.zeros(len(dc.leaves))
    g2 = .5 + np.array([-.5, .5]) / 3**.5
    pts = [[] for _ in dc.leaves]
    for a, b in dc.edges:
        i, j = (a, b) if dc.leaves[a].k >= dc.leaves[b].k else (b, a)      # i the finer
        f, c = dc.leaves[i], dc.leaves[j]
        lo, hi = c.x0, c.x0 + c.h
        d = next(d for d in range(3) if abs(f.x0[d] - hi[d]) < 1e-9 * f.h or abs(f.x0[d] + f.h - lo[d]) < 1e-9 * f.h)
        X = np.empty((4, 3))
        X[:, d] = f.x0[d] if abs(f.x0[d] - hi[d]) < 1e-9 * f.h else f.x0[d] + f.h
        u, v = (d + 1) % 3, (d + 2) % 3
        X[:, u], X[:, v] = f.x0[u] + f.h * np.repeat(g2, 2), f.x0[v] + f.h * np.tile(g2, 2)
        pts[i].append((X, j, 1)), pts[j].append((X, i, -1))
    val = {}
    dr = np.sqrt(np.diag(E))
    for i, lf in enumerate(dc.leaves):
        if not pts[i]:
            continue
        X = np.concatenate([q[0] for q in pts[i]])
        cf = dc.cell(lf.k, lf.I)
        gsh, gow = dc.gather(lf.k, lf.I)
        keys = sorted({kk for g in gsh for kk, _ in g}, key=lambda z: z[1:])
        loc = {kk: n for n, kk in enumerate(keys)}
        A = U[dc.cols[i]].reshape(-1, 3, nm)
        S = np.zeros((len(gsh), len(keys)))
        for n, g in enumerate(gsh):
            for kk, w in g:
                S[n, loc[kk]] = w
        C = np.concatenate([np.einsum('ij,jcm->icm', S, A[:len(keys)]), A[len(keys):]])
        g = lattice_eval(lf.x0, lf.h, X, True)[1]
        og = cf.own_eval(X, True)[1]
        G = np.stack([np.einsum('ni,icm->ncm', np.concatenate([g[d][:, cf.sh], og[d]], 1), C) for d in range(3)], 1) / dr
        n = 0
        for q, j, sg in pts[i]:
            k = (i, j) if sg > 0 else (j, i)
            if k in val:
                f = dc.leaves[k[0]]
                X = q
                w = r.fields(X)[0]
                dry = r.cavity.dist(X)[0] >= 0
                for p in r.parts:
                    dry |= p.dist(X)[0] <= 0
                J = (((val.pop(k) - G[n:n + 4])**2).sum((1, 2, 3)) * w**2)[~dry].sum() * f.h**2 / 4
                e[k[0]] += J * f.h
                e[k[1]] += J * dc.leaves[k[1]].h
            else:
                val[k] = G[n:n + 4]
            n += 4
    return e


def main(out, name, jobs):
    bodies, cav = cases.get(name)
    parts = [b.parts[0] for b in bodies]
    rig = Rig(bodies, cav, [], H0, 8.0)
    rig.vq = {}
    Tm = [R.Rule(parts, cav, **m) for m in MARK]

    def record(tag, j, S, t, it=None, more=False):
        dc, U, E, r = solve(rig, S)
        r.update(scene=name, job=j, it=it, tag=tag, levels=len(S), by_level=np.bincount([l.k for l in dc.leaves], minlength=len(S) + 1).tolist(),
                 mark=[R.mark(m, S, N0, ORG, H0) for m in Tm], stat={k: int(v) for k, v in rig.stat.items()})
        eta = indicator(dc, U, E) if more or j.get('eta') else None
        if eta is not None:
            r['eta'] = float(eta.sum())
        r.update(seconds=time.time() - t, total=time.time() - T0, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        with open(out, 'a') as f:
            f.write(json.dumps(r, default=lambda o: o.item() if hasattr(o, 'item') else o.tolist()) + '\n')
        print(name, j, it, 'wet', r['wet'], 'steps', r['steps'], 'whole %.1e rows %.1e reads %.1e' % (r['whole'], r['rows'], r['reads']), 'drag', np.round(np.diag(E)[:3], 4), 'mark', [m['missing'] for m in r['mark']],
              '%.0f s, peak %.2f GB' % (r['seconds'], r['peak'] / 1e9), flush=True)
        return dc, eta
    for text in jobs:
        j = {k: (v if k == 'tree' else float(v)) for k, v in (q.split('=') for q in text.split(','))}
        q = j.get('q', 8.)
        num = dict(rho=j.get('rho', 6.4 / q), gamma=j.get('gamma', 2 / q), kappa=j.get('kappa', 8 / q), beta=j.get('b', .125 * q))
        see = parts[:1] if j.get('blind') else parts
        if 'tree' in j:
            S = [np.array(a, dtype=np.int64).reshape(-1, 3) for a in json.load(open(j['tree']))]
        elif j.get('old'):
            S = draft3.split_sets(see, list(range(len(see))), cav, ORG, H0, N0, q, bq=j.get('b', .125 * q) / .125)[0]
        else:
            S = R.place(R.Rule(see, cav, edge=j.get('edge', 1.), face=j.get('face', 1.), films=bool(j.get('film', 1)), **num), cav, ORG, H0, N0)
        if 'drv' not in j:
            record(text, j, S, time.time())
            gc.collect()
            continue
        last = 0
        for it in range(int(j.get('its', 30))):
            t = time.time()
            dc, eta = record(text, j, S, t, it, True)
            json.dump([a.tolist() for a in S], open(out.replace('.jsonl', '') + '_tree.json', 'w'))
            wet_ = len(dc.leaves)
            last = time.time() - t
            if wet_ > j.get('wmax', 9000) or time.time() - T0 + 1.7 * last > j.get('tmax', 3100):
                break
            o = np.argsort(-eta)
            n = int(np.searchsorted(np.cumsum(eta[o]), j['drv'] * eta.sum())) + 1
            S = R.refine(S, [(dc.leaves[i].k, dc.leaves[i].I) for i in o[:n]], N0)
            keep = {(l.h,) + tuple(np.round((l.x0 - rig.org) * 2**30).astype(np.int64).tolist()) for l in dc.leaves}
            rig.vq = {k: v for k, v in rig.vq.items() if v is None or k in keep}
            del dc
            gc.collect()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
