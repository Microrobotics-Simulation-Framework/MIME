import sys, time, json, numpy as np
from fadex import *
def lines(stops, h, grow=1.5, H=9.):
    """even cells h up to stops[0], then growing to stops[1]"""
    n = max(int(np.ceil(stops[0] / h)), 1); l = list(np.linspace(0, stops[0], n + 1)); r = stops[1] - stops[0]; c = [l[1]]; 
    while sum(c) < r: c.append(min(c[-1] * grow, H))
    c = np.array(c[1:]) if len(c) > 1 else np.array([r]); return np.concatenate([l, stops[0] + np.cumsum(c) * r / c.sum()])
def pack(n, p):
    t = np.arange(n + 1) / n; return 1 - (1 - t) ** p
def coat(n, L, first=None):
    if first is None: return np.linspace(0, L, max(int(round(n * L)), 1) + 1)
    c = [first]
    while sum(c) < L: c.append(min(1.8 * c[-1], 1 / n))
    c = np.array(c); return np.concatenate([[0], np.cumsum(c)]) * L / c.sum()
def scene(g, way, n, p=1., L=.5, first=None, hr=None, move=0., layers=None, half=0, **k):
    X, D = pack(n, p), coat(n, L, first) if layers is None else L * (np.arange(layers + 1) / layers) ** p
    for _ in range(half): X, D = [np.sort(np.concatenate([q, (q[1:] + q[:-1]) / 2])) for q in (X, D)]
    hr = hr or 1 / n; return Scene(g, way, X, D, lines((1.7 + move * hr, 3.), hr if not move else hr * (1 + move * hr / 1.7) + 1e-9), lines((g + 2.7 + move * hr, 5.), hr if not move else hr * (1 + move * hr / (g + 2.7)) + 1e-9), **k)
if __name__ == '__main__':
    for a in sys.argv[1:]:
        k = json.loads(a); t = time.time(); ex = k.pop('extra', True); print(json.dumps(k), flush=True)
        s = scene(**k); F, i = force(s, extra=ex); k.get("nq", 3) == 3 and ex and check(s)
        print(f'RESULT {json.dumps(k)} F {F:.6f} ' + ' '.join(f'{q} {v:.2e}' for q, v in i.items()) + f' time {time.time() - t:.0f}', flush=True)
        if ex: F2, i2 = force(s, seed=5); print(f'  reordered: F {F2:.6f} change {F2 / F - 1:.1e}', flush=True)
