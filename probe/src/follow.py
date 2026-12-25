"""Follow-up: which leaf is the anchor, the read in scaled rows, thick and thin walls
between regions, and a search for non-finite numbers."""
import os
import sys
import json
import numpy as np
from cases import make, tree_block
from att2d import Model, rect, plate

here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, 'out'), exist_ok=True)
what = sys.argv[1]
out = []


def emit(rec):
    print(json.dumps(rec), flush=True)
    out.append(rec)


if what == 'anchor':
    for name in ('corner3', 'plain', 'hangfine', 'hang'):
        for s in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10):
            m = make(name, s)
            rng = np.random.default_rng(3)
            nd = m.K.shape[0]
            dk = np.sqrt(np.maximum(np.diag(m.K), 1e-300))
            g = m.B @ (rng.standard_normal(nd) / dk)
            ar = np.array([lf['area'] for lf in m.leaves])
            rec = dict(case=name, s=s, minarea=float(ar.min()), first=m.anchor_leaf[0])
            m.prepare()
            big = int(np.argmax(np.diag(m.Sfull)))
            for tag, a in (('first', m.anchor_leaf[0]), ('smallest', int(np.argmin(ar))), ('largestS', big), ('largest', int(np.argmax(ar)))):
                try:
                    m.prepare(anchors=[a])
                    us = m.passes(m.T1, g, 2)
                    u4 = m.passes(m.T4, g, 2)
                    rec[tag] = [float(m.left(g, u)) for u in us] + [float(m.left(g, u)) for u in u4] + [float(m.conds()[0]), float(np.max(np.abs(m.lam)))]
                    # read in scaled rows
                    pt = rng.standard_normal(3 * m.nl) / m.rs
                    pt[3 * a] = 0.0
                    back = m.T1t(m.B.T @ pt)
                    rec[tag + '_read'] = float(np.max(np.abs(back - pt) * m.rs) / np.max(np.abs(pt) * m.rs))
                except Exception as ex:
                    rec[tag] = repr(ex)[:80]
            emit(rec)
if what == 'walls':
    r2 = tree_block(2, 2, 4, 4)
    for tag, bodies in (('thick wall 1.6', [rect(2.6, -1, 4.2, 7)]), ('thick oblique', [plate((-1, 0.5), (7, 5.1), 1.7)]),
                        ('thin 0.21', [plate((-1, 1.37), (7, 4.21), 0.21)]), ('thin 1e-3', [plate((-1, 1.37), (7, 4.21), 1e-3)]),
                        ('thin 1e-6', [plate((-1, 1.37), (7, 4.21), 1e-6)])):
        m = Model(6, bodies, r2, 1)
        m.prepare()
        rng = np.random.default_rng(3)
        nd = m.K.shape[0]
        dk = np.sqrt(np.maximum(np.diag(m.K), 1e-300))
        g = m.B @ (rng.standard_normal(nd) / dk)
        rec = dict(tag=tag, **{k: float(v) for k, v in m.describe().items()})
        rec['setsizes'] = [int((m.setid == r).sum()) for r in m.anchors]
        rec['G1'] = [float(m.left(g, u)) for u in m.passes(m.T1, g, 2)]
        rec['G4'] = [float(m.left(g, u)) for u in m.passes(m.T4, g, 2)]
        rec['condS'] = float(m.conds()[0])
        # which side of the wall is each leaf's centre on (for one-bit leaves)
        b = bodies[0]
        cen = np.array([[lf['x0'] + lf['Wh'] / 2, lf['y0'] + lf['Wh'] / 2] for lf in m.leaves])
        e = b.V[1] - b.V[0]
        side = np.sign((cen - b.V.mean(axis=0)) @ np.array([-e[1], e[0]]) if tag != 'thick wall 1.6' else cen[:, 0] - 3.4)
        one = np.array([lf['nbits'] == 1 or not m._two(lf) for lf in m.leaves])
        A = np.nonzero(one & (side > 0))[0]
        Bq = np.nonzero(one & (side < 0))[0]
        # unit flux between two leaves on the same side, and across the wall
        def datum(i, j):
            gg = np.zeros(3 * m.nl)
            gg[3 * i], gg[3 * j] = 1.0, -1.0
            return gg
        far = lambda S: (S[0], S[np.argmax(np.linalg.norm(cen[S] - cen[S[0]], axis=1))])
        gs = datum(*far(A))
        gx = datum(A[0], Bq[np.argmin(np.linalg.norm(cen[Bq] - cen[A[0]], axis=1))])
        rec['dist_same'] = float(np.linalg.norm(cen[far(A)[0]] - cen[far(A)[1]]))
        for nm, gg in (('same', gs), ('across', gx)):
            u = m.passes(m.T1, gg, 2)[-1]
            rec['rows_' + nm] = float(np.max(np.abs(gg - m.B @ u)))
            rec['E_start_' + nm] = float(u @ m.K @ u)
            try:
                rec['E_least_' + nm] = m.least(gg)
            except Exception as ex:
                rec['E_least_' + nm] = repr(ex)[:60]
        # datum that does not sum to zero on a set
        gbad = np.zeros(3 * m.nl)
        gbad[3 * A[0]] = 1.0
        u = m.passes(m.T1, gbad, 2)[-1]
        r = (gbad - m.B @ u)[0::3]
        rec['bad_rows_at_anchors'] = [float(r[a]) for a in m.anchor_leaf]
        rec['bad_rows_elsewhere'] = float(np.max(np.abs(np.delete(r, m.anchor_leaf))))
        emit(rec)
if what == 'dbg':
    for nm, s in (('tips0', 0.1), ('pocket', 0.1), ('slitob', 0.1), ('tips', 0.01)):
        m = make(nm, s)
        rec = dict(case=nm, s=s, **{k: float(v) for k, v in m.describe().items()})
        rec['K_finite'], rec['B_finite'] = bool(np.isfinite(m.K).all()), bool(np.isfinite(m.B).all())
        rec['min_diag_K'] = float(np.nanmin(np.diag(m.K)))
        bad = []
        for i, lf in enumerate(m.leaves):
            o = m.own_of[i]
            Koo = m.K[np.ix_(o, o)]
            if (not np.isfinite(Koo).all()) or np.linalg.det(Koo) <= 0 or lf['l'].min() <= 0 or not np.isfinite(m.B[3 * i:3 * i + 3]).all():
                bad.append([i, lf['x0'], lf['y0'], lf['area'], [float(v) for v in lf['l']], [float(v) for v in Koo.ravel()]])
        rec['bad_leaves'] = bad[:6]
        cnt = [sum(1 for p in m.parts if i in p[:2]) for i in range(m.nl)]
        rec['no_parts'] = [i for i, c in enumerate(cnt) if c == 0]
        rec['anchors'] = m.anchor_leaf
        B0 = m.B[0::3][:, m.sh]
        d = np.diag(m.K)[m.sh]
        rec['zero_Sdiag'] = [i for i in range(m.nl) if not (B0[i] ** 2 / np.where(d > 0, d, 1)).sum() > 0]
        rec['nan_nodes'] = [int(k) for k in np.nonzero(~np.isfinite(np.diag(m.K)))[0][:6]]
        emit(rec)
json.dump(out, open(os.path.join(here, 'out', 'follow_%s.json' % what), 'w'))
