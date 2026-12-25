"""second ladder: random lattice poses at very small gaps, flow carried by the film, nearly nested round bodies, tilted flat ends, thin turning discs.
python lad2.py OUT.jsonl JOB ARGS"""
import sys, json, time, resource, traceback, numpy as np, lad, pick, model as M, cases25 as C
from lad import circ, walls
class Rule2(pick.Rule):
    """mode 'S': pairs ask by the size of BOTH curvatures (not their difference), by the angle between straight parts, and straight parts face to face ask their length"""
    def want(r, c, H):
        if r.mode != 'S': return super().want(c, H)
        out = np.zeros(len(c), bool)
        if not len(c): return out
        ctr = r.tw(c + .5 * H)
        for p, ask in r.single: out |= H > ask / r.rho + r.beta * np.maximum(pick.dpart(p, ctr) - H / np.sqrt(2), 0.)
        for p, q, K in r.pairs:
            if K == np.inf: th = r.gam * H
            else:
                k = abs(pick.curv(p)) + abs(pick.curv(q)); th = (r.kap * H) ** 2 * k / 2
                if p[0] == q[0] == 'l':
                    d, e = np.subtract(p[3:5], p[1:3]), np.subtract(q[3:5], q[1:3]); L, N = np.hypot(*d), np.hypot(*e)
                    th = r.kap * H * abs(d[0] * e[1] - d[1] * e[0]) / L / N; th = np.inf if H > min(L, N) / r.kap else th
                th = min(th, r.gam * H)
            if th <= 0: continue
            t = np.flatnonzero(~out)
            if not len(t): break
            out[t] = r.below(p, q, c[t], H, th)
        return out
pick.Rule = Rule2
for k in (4, 8, 16, 32): lad.RS['P%d' % k] = (.8 * max(k / 4, 1), 1 * k / 4, k, 'P'); lad.RS['S%d' % k] = (.8 * max(k / 4, 1), 1 * k / 4, k, 'S')
for k in (4, 8, 12, 16, 32): lad.RS['q%d' % k] = (.8, 1, k, 'P')
for z in (.8, 1.6, 3.2, 6.4, 12.8): lad.RS['o%g' % z] = (z, 1, 4, 'P')
old = lad.case
def case(name, g):
    if name in ('dw', 'fw'): return old(name, g)
    mot = dict(x={0: ((1, 0), 0)}, y={0: ((0, 1), 0)}, r={0: ((0, 0), 1)}); w = walls(); bx = C.box(-4, 4, -4, 4)
    if name == 'jb':                                   # disc in a round cavity, clearance 2 g, least gap g
        R = 1 + 2 * g; c = (0.13, -0.21); b = (c[0], c[1] - g); bx = dict(kind='wall', curves=[C.Curve([('a', (0, 0), R, -k * np.pi / 2, -(k + 1) * np.pi / 2) for k in range(4)], c)], velocity=(0., 0.))
        B = C.rigid(C.disc(b, 1.)); sh = [dict(parts=[circ(b, 1.)]), dict(parts=[circ(c, R, -1.)])]
    elif name in ('tw', 'ww'):                         # flat end: tw tilted by .03, ww level and wide
        a, h, t = (.4, .4, .03) if name == 'tw' else (1.2, .5, 0.); P = np.array([(-a, 0), (a, 0), (a, 2 * h), (-a, 2 * h)]); co, si = np.cos(t), np.sin(t); P = P @ np.array([[co, si], [-si, co]]); P = P - P[0] + [-a, -4 + g]; c = P.mean(0)
        B = C.rigid(C.polygon([tuple(q) for q in P - c], tuple(c))); sh = [dict(parts=[('l', *P[i], *P[(i + 1) % 4]) for i in range(4)] + [('v', *q, .2 * h) for q in P]), w]
    elif name[:2] == 'rd':                             # thin disc far from walls; g is its radius
        c = (.31, .17); B = C.rigid(C.disc(c, g)); sh = [dict(parts=[circ(c, g)]), w]
    return dict(letter='S', eq='stokes', motions=mot, axes=((1, 0), (0, 1)), report='F, T', box=bx, bodies=[B], shapes=sh)
lad.case = case
rng = np.random.default_rng(271828); RP = [(0., 0., 0.)] + [(*rng.random(2), rng.random() * np.pi / 2) for _ in range(12)]
def carried(g, R, z):
    """share of the exact film loss that the computed flow through vertical sections gives: int q_h^2 / h^3 over int q^2 / h^3 (q = x exactly), and the same for the first-order part"""
    u = R[1]['_u']; t, w = np.polynomial.legendre.leggauss(12); t, w = .5 * (t + 1), .5 * w; L = np.sqrt(2 * g); e = np.linspace(-4, 4, 1601) * L; x = .5 * (e[1:] + e[:-1]); h = 1 + g - np.sqrt(1 - x * x)
    X = np.stack([np.repeat(x, 12), -4 + (h[:, None] * t).ravel()], 1); q = (u(X)[:, 0].reshape(-1, 12) * w).sum(1) * h; E = (x * x / h ** 3).sum()
    return dict(film=float((q * q / h ** 3).sum() / E), first=float((2 * -x * (q + x) / h ** 3).sum() / E), worst=float(abs((q + x) / L).max()), x=x[::8].tolist(), q=q[::8].tolist())
def run(name, g, rs, pose, leak=0):
    if not leak: return lad.run(name, g, rs, pose)
    keep = {}; st = M.static
    def s2(*a, **k): keep['z'] = st(*a, **k); return keep['z']
    M.static = s2; r = lad.run(name, g, rs, pose); M.static = st
    try: r['carried'] = carried(g, *keep['z'])
    except Exception as e: r['carried'] = dict(error=repr(e), tb=traceback.format_exc(limit=-3))
    return r
if __name__ == '__main__':
    out, name, gs, sets, ps = sys.argv[1:6]; leak = len(sys.argv) > 6
    for g in gs.split(','):
        for s in sets.split(','):
            for i in ps.split(','):
                r = run(name, float(g), s, RP[int(i)], leak); open(out, 'a').write(json.dumps(r) + '\n')
                print({k: r.get(k) for k in ('case', 'g', 'rs', 'leaves', 'levels', 'mark', 'stop_reached', 'wall', 'peak', 'error', 'tb')}, np.diag(r['K']).tolist() if 'K' in r else '', {k: v for k, v in r.get('carried', {}).items() if k not in 'xq'}, flush=True)
