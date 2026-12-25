"""Special cases: more parts than carriers on a face, a part with a leaf on one side only,
and the cost of restoring rows inside a block of cells against restoring them globally."""
import os
import sys
import json
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from cases import make

here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, 'out'), exist_ok=True)
what = sys.argv[1]
out = []


def rowsrun(m, tag, anchors=None):
    rng = np.random.default_rng(5)
    rec = dict(tag=tag, **{k: float(v) for k, v in m.describe().items()})
    nd = m.K.shape[0]
    dk = np.sqrt(np.maximum(np.diag(m.K), 1e-300))
    g = m.B @ (rng.standard_normal(nd) / dk)
    B0 = m.B[0::3][:, m.sh]
    sv = np.linalg.svd(B0 / np.linalg.norm(B0, axis=1)[:, None], compute_uv=False)
    rec['B0_sv_last3'] = [float(v) for v in sv[-3:]]
    rec['sum0'] = float(np.abs(m.B[0::3].sum(axis=0)).max() / np.abs(m.B[0::3]).max())
    try:
        m.prepare(anchors=anchors)
        c = m.conds()
        rec['condS'], rec['minS'] = float(c[0]), float(c[1])
        for nm, T in (('G1', m.T1), ('G4', m.T4)):
            us = m.passes(T, g, 2)
            rec[nm + '_rows'] = [float(m.left(g, u)) for u in us]
    except Exception as ex:
        rec['failed'] = repr(ex)[:200]
    print(json.dumps(rec), flush=True)
    out.append(rec)


if what == 'sep':
    for name in ('sep1', 'sep2', 'sep2j', 'jump2', 'corner3'):
        rowsrun(make(name, 1e-3), name)
if what == 'onesided':
    for name, s in (('hangfine', 1e-5), ('corner3', 1e-5), ('plain', 1e-5)):
        m0 = make(name, s)
        amin = min(lf['area'] / lf['Wh'] ** 2 for lf in m0.leaves)
        rowsrun(m0, name + ' whole')
        m = make(name, s, drop=lambda lev, i, j, A: A * 4 ** lev < 1.5 * amin)
        rowsrun(m, name + ' tiny leaf dropped, one anchor')
        rowsrun(m, name + ' tiny leaf dropped, no anchor', anchors=[])
if what == 'merge':
    # block of cells [2,4] x [0,2]; rows scaled by their own strength in the local metric
    for name in ('sliver', 'plain2'):
        for s in [10.0 ** -k for k in (1, 1.5, 2, 2.5, 3, 4, 5, 6)]:
            if name == 'plain2':
                from cases import wedge
                from att2d import Model
                m = Model(6, [wedge((2.5, 1 + s), 0.05, np.pi / 4)], (lambda *a: False), 0)
            else:
                m = make(name, s)
            m.prepare()
            inb = np.array([2 <= lf['x0'] < 4 and 0 <= lf['y0'] < 2 for lf in m.leaves])
            li = np.nonzero(inb)[0]
            rows = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in li])
            Bs = m.B[rows] / m.rs[rows][:, None]
            # joined sets inside the block
            par = {i: i for i in li}

            def find(i):
                while par[i] != i:
                    i = par[i]
                return i
            wetin = []
            for (a, b, c, hi, wl, nw) in m.parts:
                if a in par and b in par:
                    par[find(a)] = find(b)
                    wetin.append(wl)
            sets = {}
            for i in li:
                sets.setdefault(find(i), []).append(i)
            t = np.zeros((len(sets), len(rows)))
            for k, mem in enumerate(sets.values()):
                for i in mem:
                    t[k, 3 * list(li).index(i)] = m.rs[3 * i]
                t[k] /= np.linalg.norm(t[k])
            Q = np.linalg.svd(t)[2][len(sets):]
            # functions wholly inside the block
            cnt_in = np.zeros(m.nn, int)
            for i in li:
                seen = set()
                for r in m.leaves[i]['res']:
                    seen.update(r)
                for k in seen:
                    cnt_in[k] += 1
            inside = np.nonzero((cnt_in == m.use) & (m.use > 0))[0]
            C = np.sort(np.concatenate([2 * inside, 2 * inside + 1]))
            C = C[np.diag(m.K)[C] > 0]

            def gram(cols):
                d = np.sqrt(np.diag(m.K)[cols])
                ck = cholesky(m.K[np.ix_(cols, cols)] / np.outer(d, d), lower=True)
                Y = solve_triangular(ck, ((Q @ Bs[:, cols]) / d).T, lower=True)
                return Y.T @ Y
            allc = np.nonzero(np.diag(m.K) > 0)[0]
            Al, Ag = gram(C), gram(allc)
            el = np.linalg.eigvalsh(Al)
            eg = np.linalg.eigvalsh(Ag)
            # worst ratio of local to global restoring energy
            sg = cholesky(Ag + 0 * np.eye(len(Ag)), lower=True)
            try:
                X = solve_triangular(sg, np.linalg.inv(Al), lower=True)   # not used for the ratio below
                cl = cholesky(Al, lower=True)
                Z = solve_triangular(cl, sg, lower=True)                   # Al^-1/2 sg
                ratio = float(np.sqrt(np.linalg.eigvalsh(Z.T @ Z)[-1]))
            except Exception as ex:
                ratio = float('nan')
            rec = dict(tag=name, s=s, leaves_in=len(li), sets_in=len(sets), wet_inside=[float(w) for w in wetin],
                       rows=len(rows), ncols=len(C), local_min=float(el[0]), global_min=float(eg[0]),
                       norm_local=float(1 / np.sqrt(max(el[0], 1e-300))), norm_global=float(1 / np.sqrt(eg[0])), worst_ratio=ratio,
                       condS=float(m.conds()[0]))
            print(json.dumps(rec), flush=True)
            out.append(rec)
json.dump(out, open(os.path.join(here, 'out', 'special_%s.json' % what), 'w'))
