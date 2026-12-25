"""python kick.py out.json "path set weight ridge mode small h [n]" / ...   mode line: both sides of a lattice line at shrinking distance; scan: 40 even places."""
import sys, json, time, numpy as np
from geom import Scene, Solid, rect, turn
from fl import Space, Cycle
D = rect(0, 0, 9, 6)


def scene(p, X):
    W = Solid(outline=[D]); p, _, e = p.partition('_'); X = X + float(e or 0)            # e: which line (0, .5) or none (.27)
    if p == 'side': return Scene(D, [W, Solid([rect(3.4 + X, 2.3, 6 + X, 3.9)], body=0)], [(4.7 + X, 3.1)])
    if p == 'slide': return Scene(D, [W, Solid([rect(3.4 + X, .01, 6 + X, 1.61)], body=0)], [(4.7 + X, .8)])
    if p == 'tilt': q = turn(rect(-1.3, -.8, 1.3, .8), .35); q = q - [q[:, 0].max(), 0] + [6 + X, 3.1]; return Scene(D, [W, Solid([q], body=0)], [q.mean(0)])
    if p == 'tip': return Scene(D, [W, Solid([rect(5.45, 1 + X, 6.05, 3 + X)], body=0)], [(5.75, 2 + X)])      # over the strip where two cells meet: they first touch above its end
    if p == 'thin': return Scene(D, [W, Solid([rect(4.37, 1 + X, 4.42, 3 + X)], body=0)], [(4.4, 2 + X)])
    if p == 'two': return Scene(D, [W, Solid([rect(2.4, 2.3, 4.99, 3.9)], body=0), Solid([rect(5, 1 + X, 7, 3 + X)], body=1)], [(3.7, 3.1), (6, 2 + X)])


def force(p, X, deg, wt, ridge, small, n, h=1.):
    sp = Space(scene(p, X).placed(0., (9., 9.)), h, deg, wt); C = Cycle(sp, sp.rows(n, small=small), 1, ridge, 0); F = []
    for q in np.eye(sp.nq): F.append((*C.exact(q), q))
    E = C.energy(F, 0); return [E.ravel().tolist(), [float(ridge * (x * x).sum()) for x, _, _ in F], C.L[0].n]


if __name__ == '__main__':
    f = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        a = c.split(); p, deg, wt, ridge, mode, small = a[:6]; ridge, small = float(ridge), float(small); h = float(a[6]) if len(a) > 6 else 1.; n = int(a[7]) if len(a) > 7 else 8; r = dict(h=h, path=p, set=deg, wt=wt, ridge=ridge, mode=mode, small=small, n=n); t = time.time()
        try:
            go = lambda X: force(p, X, deg, wt, ridge, small, n, h)
            if mode == 'line':
                r['out'] = []
                for d in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
                    F = [go(k * d) for k in (-2, -1, 1, 2)]; R = np.array([x[0] for x in F]); m = int(np.sqrt(R.shape[1])); g = np.sqrt(np.abs(R[1].reshape(m, m).diagonal())); s = np.outer(g, g).ravel()
                    j = (2 * R[1] - R[0] - 2 * R[2] + R[3]) / s; r['out'].append([d, float(np.abs(j).max()), float(np.abs(R[1] - R[2]).max() / s.max()), F[0][2], F[3][2]])
            else:
                b = float(mode); F = [go(-.0301 + b * k) for k in range(40)]; R = np.array([x[0] for x in F]); m = int(np.sqrt(R.shape[1])); g = np.sqrt(np.abs(R[0].reshape(m, m).diagonal())); j = np.abs(R[2:] - 2 * R[1:-1] + R[:-2]) / np.outer(g, g).ravel(); r['out'] = np.sort(j.max(1))[::-1][:6].tolist() + [float(np.median(j.max(1)))]
        except Exception as e: import traceback; r['error'] = repr(e)[:200]; r['tb'] = traceback.format_exc()[-500:]
        r['t'] = round(time.time() - t, 1); f.write(json.dumps(r) + '\n'); f.flush(); print(r, flush=True)
