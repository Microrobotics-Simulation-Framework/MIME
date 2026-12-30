"""claims.py NAME...: speed equal on both sides of every face and nought on the room's walls; power matrix positive; the same bodies in a room twice as wide against that room's own reference"""
import sys, json, copy, os, numpy as np, ref8, score8, form
from scene8 import Scene
H = os.path.dirname(os.path.abspath(__file__))
def shift(d, v):
    d = copy.deepcopy(d); d['room'] = [16., 12.]; d['name'] += '-wide'
    import gen8
    B = []
    for b in d['bodies']: p = dict(b['pose']); p['c'] = [p['c'][0]+v[0], p['c'][1]+v[1]]; B.append({**b, 'pose': p, 'outline': (np.array(b['outline'])+v).tolist()})
    d['bodies'] = B; d['loads'] = gen8.basic(B); return d
for n in sys.argv[1:]:
    p = H+'/scenes/%s.json' % n; S = Scene(p); r = form.solve(S, 1.); out = dict(scene=n); u = 0.
    for b in S.bodies:
        P = b.outline; e = np.roll(P, -1, 0)-P; L = np.hypot(*e.T); q = np.random.default_rng(0).choice(len(P), 200, p=L/L.sum()); t = np.random.default_rng(1).random(200)[:, None]; m = np.stack([e[q, 1], -e[q, 0]], 1)/L[q, None]; x = P[q]+t*e[q]; a, c = r['at'](x+1e-8*m), r['at'](x-1e-8*m); u = max(u, float((abs(a-c).max((0, 1))/abs(c).max((0, 1))).max()))
    s = np.linspace(.01, .99, 60); R = S.room; w = np.r_[np.c_[s*R[0], 0*s+1e-9], np.c_[s*R[0], 0*s+R[1]-1e-9], np.c_[0*s+1e-9, s*R[1]], np.c_[0*s+R[0]-1e-9, s*R[1]]]; out['jump over faces'] = u; out['on the walls'] = float((abs(r['at'](w)).max((0, 1))/abs(c).max((0, 1))).max()); Q = np.asarray(r['P']); d = 1/np.sqrt(np.diag(Q)); out['least of P, scaled'] = float(np.linalg.eigvalsh((Q+Q.T)/2*d*d[:, None])[0]); out['unlike halves of P'] = float(abs(Q-Q.T).max()/abs(Q).max()); out['n'] = r['n']
    if not S.old and not S.laws and all(l.get('main', True) for l in S.loads):
        d = shift(S.d, [3.85, 2.95]); W = Scene(d); z = ref8.solved(W, ref8.tris(W, 1.), 'pardiso').P; g = form.solve(W, 1.); c = score8.compare(W, g['P'], z); k = [S.names.index(v) for v in W.names]; z0 = np.load(H+'/refs/%s.npz' % n)['P']; c0 = score8.compare(S, r['P'], z0); out |= dict(wide=[c['worst'], c['mix'], g['n']], here=[c0['worst'], c0['mix'], r['n']])
    print(json.dumps(out), flush=True); open('claims.jsonl', 'a').write(json.dumps(out)+'\n')
