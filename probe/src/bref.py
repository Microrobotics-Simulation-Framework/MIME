"""Reference for one spinning ellipse in a unit box by a fitted turning mesh (ref.py). python bref.py OUT.json key=value ... : a b mu rhob V (speed), ang, turns, x0 y0, pin (1: centre driven at V, 0: free), drift Wx Wy, nt nr spt"""
import sys, json, time, numpy as np, ref
class Grid:
    """rings of points between ellipse and box; inner rings turn with the body, outer ones stand; after one sector the labels move on by one"""
    def __init__(s, a, b, nt, nr, r1, L=1.):
        s.a, s.b, s.nt, s.L, s.m, s.rnd = a, b, nt, L, 0, abs(a - b) < 1e-14; M = s.M = 2 * nt; q = 1.; f = lambda q: r1 * sum(q ** k for k in range(nr)) - 1.
        lo, hi = 1., 3.
        for _ in range(60): q = .5 * (lo + hi); lo, hi = (q, hi) if f(q) < 0 else (lo, q)
        z = np.r_[0, np.cumsum(r1 * q ** np.arange(nr))]; z /= z[-1]; s.s = np.zeros(2 * nr + 1); s.s[0::2] = z; s.s[1::2] = .5 * (z[1:] + z[:-1]); t = np.clip((s.s - .15) / .5, 0, 1); s.f = 1 - t ** 3 * (10 - 15 * t + 6 * t * t); s.th = 2 * np.pi * np.arange(M) / M; s.D = 2 * np.pi / nt; K = 2 * nr + 1; id_ = lambda k, j: k * M + j % M; T = []
        for k in range(nr):
            for j in range(nt):
                n = lambda p, q: id_(2 * k + p, 2 * j + q); T += [[n(0, 0), n(2, 0), n(2, 2), n(1, 0), n(2, 1), n(1, 1)], [n(0, 0), n(2, 2), n(0, 2), n(1, 1), n(1, 2), n(0, 1)]]
        s.T = np.array(T); s.face = np.arange(M); s.wall = np.arange((K - 1) * M, K * M); s.K = K
    def box(s, p): c, q = np.cos(p), np.sin(p); return s.L / 2 + s.L / 2 * np.stack([c, q], -1) / np.maximum(abs(c), abs(q))[..., None]
    def body(s, p, al): z = p - al; r = 1 / np.sqrt((np.cos(z) / s.a) ** 2 + (np.sin(z) / s.b) ** 2); return r[..., None] * np.stack([np.cos(p), np.sin(p)], -1)
    def places(s, pose): al = 0. if s.rnd else pose[2]; p = s.th[None] + s.f[:, None] * (al - s.m * s.D); w = s.s[:, None, None]; return ((1 - w) * (pose[:2] + s.body(p, al)) + w * s.box(p)).reshape(-1, 2)
    def relabel(s, r):
        if s.rnd: return
        while r.pose[0][2] - s.m * s.D > .5 * s.D:
            def f(v):
                v = v.reshape(s.K, s.M, 2); o = np.empty_like(v)
                for k in range(s.K):
                    j = np.arange(s.M) - 2 * s.f[k]; i = np.floor(j + 1e-12).astype(int); t = (j - i)[0]; t = 0. if abs(t) < 1e-9 else t; pts = np.arange(-2, 4); c = [np.prod([(t - q) / (p - q) for q in pts if q != p]) for p in pts]; o[k] = sum(cc * v[k, (i + p) % s.M] for cc, p in zip(c, pts))
                return o.reshape(-1, 2)
            r.v, r.vm = f(r.v), f(r.vm); s.m += 1; r.X, r.Xm = s.places(r.pose[0]), s.places(r.posem[0])
D = dict(a=.2, b=.12, mu=4.5e-4, rhob=10., V=0., ang=.7, turns=10., x0=.52, y0=.47, pin=1, Wx=0., Wy=0., nt=64, nr=16, r1=.03, spt=120, th0=.3, budget=3300.)
def main(p):
    t0 = time.time(); g = Grid(p['a'], p['b'], int(p['nt']), int(p['nr']), p['r1']); c = np.array([p['x0'], p['y0']]); pose = np.r_[c, 0. if g.rnd else p['th0']]
    g.m = int(round(pose[2] / g.D)); X = g.places(pose); V = p['V'] * np.array([np.cos(p['ang']), np.sin(p['ang'])]); m = p['rhob'] * np.pi * p['a'] * p['b']; I = m * (p['a'] ** 2 + p['b'] ** 2) / 4
    def start(x):                                              # the rig's own start: the twist spread to the walls by its weight
        r = x - c; q, z = np.cos(pose[2]), np.sin(pose[2]); y = np.stack([q * r[:, 0] + z * r[:, 1], -z * r[:, 0] + q * r[:, 1]], 1); f = np.maximum((np.sqrt((y[:, 0] / p['a']) ** 2 + (y[:, 1] / p['b']) ** 2) - 1) * min(p['a'], p['b']), 0); w = 4 * x[:, 0] * (1 - x[:, 0]) * x[:, 1] * (1 - x[:, 1]); return (w / np.maximum(f + w, 1e-300))[:, None] * (V + np.stack([-r[:, 1], r[:, 0]], 1))
    B = [dict(c=c, Om=1., rho=p['rhob'], face=g.face, TS=None, slip=True, rig=g.face, mass=m, inertia=I)]; r = ref.Ref(X, g.T, B, g.wall, 1., p['mu'], start, mover=lambda s, q: g.places(q[0]), hold=[V] if p['pin'] else None, W=(p['Wx'], p['Wy'])); r.pose[0] = pose.copy(); r.posem[0] = pose.copy(); r.U[0] = np.r_[V, 1.]; r.Um[0] = r.U[0].copy(); rr = X[g.face] - c; r.v[g.wall] = 0; r.v[g.face] = V + np.stack([-rr[:, 1], rr[:, 0]], 1); r.vm = r.v.copy()
    T = p['turns'] * 2 * np.pi; dt = 2 * np.pi / p['spt']; d = dt / 64; ts = [0.]
    while d < dt: ts.append(ts[-1] + d); d *= 1.15
    n = int(np.ceil((T - ts[-1]) / dt)); ts += list(ts[-1] + (T - ts[-1]) * np.arange(1, n + 1) / n); stop = 'end'
    for a, b in zip(ts[:-1], ts[1:]):
        g.relabel(r)
        try: r.step(b - a)
        except Exception as e: stop = repr(e)[:100]; break
        if time.time() - t0 > p['budget']: stop = 'budget'; break
    return dict(p=p, stop=stop, t=ts[1:len(r.log) + 1], r=[q[0] for q in r.log], nodes=len(X), seconds=time.time() - t0)
if __name__ == '__main__':
    out = []
    for a in ' '.join(sys.argv[2:]).split(','):
        p = dict(D)
        for q in a.split(): k, v = q.split('='); p[k] = float(v)
        o = main(p); out.append(o); print({k: v for k, v in p.items() if v != D[k]}, o['stop'], '%.0fs' % o['seconds'], len(o['t']), 'steps', o['nodes'], 'nodes', np.round(o['r'][-1], 6).tolist() if o['r'] else '', flush=True); json.dump(out, open(sys.argv[1], 'w'))
