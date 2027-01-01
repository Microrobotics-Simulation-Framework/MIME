"""cutin.py N LEVEL: R10MX2's scenes with every piece cut in N equal ones: does the answer depend on how an outline is told? (the way does, away from the skin)"""
import sys, json, numpy as np, form as fo, outline as ol, rest
N = int(sys.argv[1]); lev = float(sys.argv[2])
def split(R):
    o = []
    for s in ol.rows(R):
        X = ol.at(s, np.arange(N+1)/N)[0]; o += [[*X[i], *X[i+1], s[4]/N, 0] for i in range(N)]
    return ol.mark(ol.rows(o))
for z in json.load(open('rest_ref.json')):
    k = z['k']
    if k[7] not in (0., 2000.) or k[0] not in ('disc', 'half', 'box') or k[2] not in (0., 45.) or k[6] not in (.1, .01, .001): continue
    for cut in (0, 1):
        F = fo.Form((8, 6), [dict(shape='rows', rows=(split(r).tolist() if cut else r)) for r in z['rows']], 1., level=lev); r = rest.resist(F, z['q'], k[7])[0]; print('%-44s cut in %d' % (' '.join('%s' % v for v in k), N if cut else 1), np.round(100*(np.diag(r)[:3]/np.diag(np.array(z['R']))[:3]-1), 3), F.n, flush=True)
