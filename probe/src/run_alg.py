"""Rows, transpose, worst-case factors, anchors and the planted control at a list of cases."""
import os
import sys
import json
import numpy as np
from cases import make

names = sys.argv[1].split(',')
NN = int(sys.argv[3]) if len(sys.argv) > 3 else 6
sizes = [float(x) for x in sys.argv[2].split(',')]
out = []
for name in names:
    for s in sizes:
        rng = np.random.default_rng(7)
        try:
            m = make(name, s, NN)
            m.prepare()
        except Exception as ex:
            print(name, s, 'FAILED', repr(ex)[:200], flush=True)
            out.append(dict(case=name, s=s, failed=repr(ex)[:200]))
            continue
        nd = m.K.shape[0]
        rec = dict(case=name, s=s, **{k: float(v) for k, v in m.describe().items()})
        rec['sum0'] = float(np.abs(m.B[0::3].sum(axis=0)).max() / np.abs(m.B[0::3]).max())
        dk = np.sqrt(np.maximum(np.diag(m.K), 1e-300))
        g = m.B @ (rng.standard_normal(nd) / dk)
        for nm, T, Tt in (('G1', m.T1, m.T1t), ('G4', m.T4, m.T4t)):
            us = m.passes(T, g, 2)
            rec[nm + '_rows'] = [float(m.left(g, u)) for u in us]
            f = rng.standard_normal(nd) * dk
            u, p = T(g), Tt(f)
            rec[nm + '_tr1'] = float(abs(u @ f - g @ p) / (np.linalg.norm(u * dk) * np.linalg.norm(f / dk)))
            p2 = p + Tt(f - m.B.T @ p)
            rec[nm + '_tr2'] = float(abs(us[1] @ f - g @ p2) / (np.linalg.norm(us[1] * dk) * np.linalg.norm(f / dk)))
            # read: T' B' p = p up to the anchors
            pt = rng.standard_normal(3 * m.nl)
            pt[0::3][m.anchor_leaf] = 0.0
            # make each set's mean multipliers relative to its anchor (anchor = 0 already)
            back = Tt(m.B.T @ pt)
            rec[nm + '_read'] = float(np.max(np.abs(back - pt)) / np.max(np.abs(pt)))
        c = m.conds()
        rec['condS'], rec['minS'], rec['condS4'], rec['minS4'] = [float(v) for v in c]
        try:
            w = m.worst()
            rec.update({'w_' + k: float(v) for k, v in w.items()})
            E = m.least(g)
            rec['G1_white'] = float(np.sqrt(m.T1(g) @ m.K @ m.T1(g) / E))
            rec['G4_white'] = float(np.sqrt(m.T4(g) @ m.K @ m.T4(g) / E))
        except Exception as ex:
            rec['worst_failed'] = repr(ex)[:100]
        # anchors: 5 other choices (one set only: move the first set's anchor)
        base = rec['G1_rows'][0]
        alt = []
        first = np.nonzero(m.setid == m.setid[m.anchor_leaf[0]])[0]
        for a in rng.choice(first, size=min(5, len(first)), replace=False):
            m.prepare(anchors=[int(a)] + m.anchor_leaf[1:])
            alt.append(float(m.left(g, m.T1(g))))
        rec['anchor_rows'] = alt
        m.prepare()
        # control: one mean row off by 1e-10 in the carrier
        clean = max(rec['G1_rows'][0], 1e-16)
        hits1 = hits2 = 0
        v1, v2 = [], []
        cand = [i for i in range(m.nl) if i not in m.anchor_leaf]
        ntry = min(30, len(cand))
        for leaf in rng.choice(cand, size=ntry, replace=False):
            us = m.passes(m.T1, g, 2, plant=(int(leaf), 1 + 1e-10))
            a, b = m.left(g, us[0]), m.left(g, us[1])
            v1.append(float(a))
            v2.append(float(b))
            hits1 += (a > 1e-12 and a > 30 * clean)
            hits2 += (b > 1e-12 and b > 30 * clean)
        rec['ctl'] = [int(hits1), int(hits2), int(ntry), float(min(v1)), float(max(v1)), float(max(v2))]
        # the same planting, read with a unit datum on the planted leaf itself (flux from it to the anchor)
        hf = 0
        vf = []
        for leaf in rng.choice(cand, size=ntry, replace=False):
            e = np.zeros(3 * m.nl)
            e[3 * int(leaf)] = 1.0
            e[3 * m.anchor_leaf[list(m.anchors).index(m.setid[int(leaf)])]] = -1.0
            c0 = m.left(e, m.T1(e))
            a1 = m.left(e, m.T1(e, plant=(int(leaf), 1 + 1e-10)))
            vf.append(float(a1))
            hf += (a1 > 1e-12 and a1 > 30 * c0)
        rec['ctl_unit'] = [int(hf), int(ntry), float(min(vf)), float(max(vf))]
        print(json.dumps(rec), flush=True)
        out.append(rec)
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'), exist_ok=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'alg_%s_%d.json' % (names[0], NN)), 'w'))
