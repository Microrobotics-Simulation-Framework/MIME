"""the pushed block started at places shifted over one room cell, two steps: way it goes and energy, against the shift; each change of the count of room functions is halved in on and its jump read. python cross.py OUT [n=33 dt=.05 steps=2 most=3]"""
import sys, json, io, contextlib, numpy as np, sps
kv = {a: float(b) for a, b in (z.split('=') for z in sys.argv[2:])}; n, dt, steps, most = int(kv.get('n', 33)), kv.get('dt', .05), int(kv.get('steps', 2)), int(kv.get('most', 3)); C = sps.C0.copy(); cell = .4
def go(q, tmp=sys.argv[1] + '.tmp'):
    sps.C0 = C + [q, 0.]
    with contextlib.redirect_stdout(io.StringIO()): sps.run('dense', tmp, cell=cell, dt=dt, T=dt * steps, say=0, tol=1e-10)
    r = json.load(open(tmp))['rows']; return dict(q=q, n=[z['n'] for z in r], way=[r[-1]['pose'][0] - C[0] - q, r[-1]['pose'][1] - C[1], r[-1]['pose'][2] - .3], K=r[-1]['K'], E=r[-1]['E'])
R = [go(q) for q in np.linspace(-cell / 2, cell / 2, n)]; J = []; f = lambda r: np.array(r['way'] + [r['K'], r['E']])
for a, b in zip(R[:-1], R[1:]):
    if a['n'] == b['n'] or len(J) >= most: continue
    s = (f(b) - f(a)) / (b['q'] - a['q'])
    while b['q'] - a['q'] > 1e-8:
        m = go((a['q'] + b['q']) / 2)
        if m['n'] == a['n']: a = m
        else: b = m
    J.append(dict(q=a['q'], n=[a['n'], b['n']], jump=(f(b) - f(a)).tolist(), rel=((f(b) - f(a)) / f(a)).tolist())); print(J[-1], flush=True); json.dump(dict(places=R, jumps=J), open(sys.argv[1], 'w'))
json.dump(dict(places=R, jumps=J), open(sys.argv[1], 'w')); w = np.array([f(r) for r in R]); print('way x', w[:, 0]); print('spread %', 100 * (w.max(0) - w.min(0)) / abs(w.mean(0))); print('counts', [r['n'] for r in R])
