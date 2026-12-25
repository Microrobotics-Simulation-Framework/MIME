"""thin.py I N: geometry only, cases I mod N: principal extents of each cut leaf (root of 12 x the eigenvalues of the wet volume's second moments, over the cell size) and its box extents; one line a case to out/thin_I.jsonl"""
import json, os, sys
import numpy as np
T = json.load(open('cases.json'))
i, n = int(sys.argv[1]), int(sys.argv[2])
only = float(sys.argv[3])
os.environ['BODY_R'] = str(only)
import geom, disc
os.makedirs('out', exist_ok=True)
K = [k for k in sorted(T) if T[k]['a'] == only][i::n]
with open('out/thin_%g_%d.jsonl' % (only, i), 'w') as g:
    for k in K:
        c = T[k]
        r = geom.Rig(c['off'], c['d'], c.get('ecc', c['b'] - c['a'] - c['gap']), c['h'], c['L'], c['m'])
        out = []
        old = r.vol_quad
        d = disc.Disc.__new__(disc.Disc)
        d.rig = r
        d.find_leaves()
        for l in d.leaves:
            s = l.vol / l.h**3
            if s > 0.999999:
                continue
            P, W = l.q
            x = (P - l.x0) / l.h
            m = (W[:, None] * x).sum(0) / W.sum()
            y = x - m
            e = np.sqrt(np.maximum(12 * np.linalg.eigvalsh((W[:, None] * y).T @ y / W.sum()), 0))
            b = np.sort(l.l / l.h)
            out.append([l.k, float(s)] + e.tolist() + b.tolist())
        out = np.array(out)
        rec = dict(case=k, cut=len(out))
        # thinnest by principal extent; thinnest among layers (both other extents over a half), strips, corners
        kind = np.where((out[:, 3] > 0.5) & (out[:, 4] > 0.5), 0, np.where(out[:, 4] > 0.5, 1, 2))
        o = np.argsort(out[:, 2])
        rec['thinnest'] = [[int(kind[j])] + [float('%.4g' % v) for v in out[j]] for j in o[:5]]
        for t, nm in enumerate(('layer', 'strip', 'corner')):
            q = [j for j in o if kind[j] == t]
            rec[nm] = dict(number=len(q), five=[[float('%.4g' % v) for v in out[j]] for j in q[:5]])
        g.write(json.dumps(rec) + '\n')
        g.flush()
