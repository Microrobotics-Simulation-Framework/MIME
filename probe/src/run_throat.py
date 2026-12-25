"""Throats: condition of the scalar matrix and the rows left, against the width."""
import os
import sys
import json
import numpy as np
from cases import make

name = sys.argv[1]
sizes = [float(x) for x in sys.argv[2].split(',')]
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, 'out'), exist_ok=True)
out = []
for s in sizes:
    rng = np.random.default_rng(11)
    rec = dict(case=name, s=s)
    try:
        m = make(name, s)
        rec.update({k: float(v) for k, v in m.describe().items()})
        m.prepare()
    except Exception as ex:
        rec['failed'] = repr(ex)[:200]
        print(json.dumps(rec), flush=True)
        out.append(rec)
        continue
    nd, nl = m.K.shape[0], m.nl
    c = m.conds()
    rec['condS'], rec['minS'], rec['condS4'], rec['minS4'] = [float(v) for v in c]
    cx = np.array([lf['x0'] + lf['Wh'] / 2 for lf in m.leaves])
    dk = np.sqrt(np.maximum(np.diag(m.K), 1e-300))
    # forced: unit flux from the far left leaf to the far right leaf (must pass the throat)
    gf = np.zeros(3 * nl)
    il, ir = int(np.argmin(cx)), int(np.argmax(cx))
    gf[3 * il], gf[3 * ir] = 1.0, -1.0
    gw = m.B @ (rng.standard_normal(nd) / dk)
    # no net flux through the throat: a source and a sink on the same side
    left = np.nonzero(cx < 2.0)[0]
    gn = np.zeros(3 * nl)
    gn[3 * left[0]], gn[3 * left[-1]] = 1.0, -1.0
    for dn, g in (('forced', gf), ('white', gw), ('noflux', gn)):
        for nm, T in (('G1', m.T1), ('G4', m.T4)):
            us = m.passes(T, g, 3)
            rec['%s_%s' % (nm, dn)] = [float(m.left(g, u)) for u in us]
            # backward measure: rows left against |B| |u|
            u = us[1]
            den = np.abs(m.B) @ np.abs(u)
            bw = np.max((np.abs(g - m.B @ u) / np.maximum(den, 1e-300))[den > 0])
            rec['%s_%s_bw' % (nm, dn)] = float(bw)
            rec['%s_%s_umax' % (nm, dn)] = float(np.max(np.abs(u * dk)))
            if s >= 1e-4:
                try:
                    rec['%s_%s_fac' % (nm, dn)] = float(np.sqrt(u @ m.K @ u / m.least(g)))
                except Exception:
                    pass
    print(json.dumps(rec), flush=True)
    out.append(rec)
json.dump(out, open(os.path.join(here, 'out', 'throat_%s.json' % name), 'w'))
