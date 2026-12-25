"""Events: a body crosses a lattice line or point; second difference of the force at the event, at several distances."""
import sys, json, numpy as np
from geo import *; from one import *


def rot(p, th, c=(0, 0)):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return (np.asarray(p) - c) @ R.T + c


def rect(x0, x1, y0, y1): return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def comb(rng, h, lens, w, gap, th, bar=.6):
    """bar with fins pointing down; lengths in cells; returns polygons, tips"""
    ps = []; x = 0; tips = []
    tot = sum([w] * len(lens)) + gap * (len(lens) - 1)
    for L in lens:
        ps.append(rot(rect(x, x + w, -L, .1) * h, th)); x += w + gap
        tips.append(ps[-1][np.argmin(ps[-1][:, 1])])
    ps.append(rot(rect(0, tot, 0, bar) * h, th)); return ps, tips


def make(kind, seed, N):
    rng = np.random.default_rng(1000 * seed + 7); h = 1 / N; U = rng.uniform; cx = (N // 2 + int(rng.integers(-1, 1))) * h; ly = (N // 2 + int(rng.integers(-1, 1))) * h
    if kind == 'birth':                                    # outline through a lattice point
        k = int(rng.integers(3)); c = np.array([U(.4, .6), U(.4, .6)])
        p = disc((0, 0), U(.12, .2)) if k == 0 else disc((0, 0), U(.14, .2), 48, U(.4, .8), U(0, 3)) if k == 1 else box((0, 0), U(.2, .35), U(.15, .3), U(.1, 1.4))
        m = int(rng.integers(len(p))); q = p[m] + U(.2, .8) * (p[(m + 1) % len(p)] - p[m]); e = p[(m + 1) % len(p)] - p[m]; nn = np.array([e[1], -e[0]]) / np.hypot(*e)
        P = np.array([cx, ly]); return lambda d: [(1, p - q + P + d * nn)], 1
    if kind == 'flat':                                     # flat side over a line
        x0, y0, a, b = U(.3, .4), U(.3, .4), U(.2, .35), U(.2, .35); y0 = round(y0 / h) * h
        return lambda d: [(1, rect(x0, x0 + a, y0 + d, y0 + b))], 1
    if kind == 'cut1':                                     # one corner leaves a cell through a line, the cell is cut in two
        p = box((0, 0), U(.2, .3), U(.15, .3), U(.5, 1.1)); t = p[np.argmin(p[:, 1])]; P = np.array([cx + U(.3, .7) * h, ly])
        return lambda d: [(1, p - t + P - [0, d])], 1
    if kind == 'plate1':
        p = box((0, 0), U(.25, .4), U(.05, .2) * h, U(.9, 2.2)); t = p[np.argmin(p[:, 1])]; P = np.array([cx + U(.3, .7) * h, ly])
        return lambda d: [(1, p - t + P - [0, d])], 1
    if kind in ('comb2', 'comb3', 'rods2'):                # second tip leaves the cell while the first is already out
        w = U(.08, .15); gp = U(.12, .22); th = U(-.12, .12); nf = 3 if kind == 'comb3' else 2
        L = [U(1.5, 1.7) for _ in range(nf)]; L[0] = 1.6 + U(.15, .5) + .3 * abs(th)
        if nf == 3: L[2] = L[0] + U(.1, .3)
        ps, tips = comb(rng, h, L, w, gp, th); tt = tips[1]; P = np.array([cx + .5 * h + (0 if nf == 3 else .1 * h), ly])
        if kind == 'rods2':
            qs = [rot(p, .0) for p in ps[:2]]; return lambda d: [(1, qs[0] - tt + P), (2, qs[1] - tt + P - [0, d])], 2
        return lambda d: [(1, p - tt + P - [0, d]) for p in ps], 1
    if kind == 'plate0':                                   # a plate of no thickness at all
        L, a = U(.25, .4), U(.9, 2.2); v = L * np.array([np.cos(a), np.sin(a)]); P = np.array([cx + U(.3, .7) * h, ly]); p = np.array([[0, 0], v])
        return lambda d: [(1, p + P - [0, d])], 1
    if kind == 'tippt':                                    # a corner passes through a lattice point
        p = box((0, 0), U(.2, .3), U(.15, .3), U(.5, 1.1)); t = p[np.argmin(p[:, 1])]; P = np.array([cx, ly]); a = U(-.5, .5)
        return lambda d: [(1, p - t + P - d * np.array([np.sin(a), np.cos(a)]))], 1
    if kind in ('star', 'stark'):                          # three arms cut one cell in three; at the event two arms are equally long (stark: third shorter)
        P = np.array([cx + U(.4, .6) * h, ly + U(.4, .6) * h]); t0 = U(0, 2.1); w = U(.06, .12) * h; L = np.array([U(1.0, 1.2)] * 2 + [U(.75, .85) if kind == 'stark' else U(1.3, 1.5)])
        an = np.pi / 2 * np.array([0, 1, 2]) + U(-.25, .25) + np.pi / 2 * int(rng.integers(4)); L[0] = L[1] = U(1.0, 1.2)
        arm = lambda k, l: rot(rect(-w, l * h, -w, w), an[k]) + P
        return lambda d: [(1, arm(0, L[0] + d / h)), (1, arm(1, L[1] - d / h)), (1, arm(2, L[2]))], 1
    if kind == 'starn':                                    # short third arm: its lower edge sweeps through the cell's lower left corner
        P = np.array([cx + U(.45, .55) * h, ly + U(.45, .55) * h]); w = U(.04, .08) * h; q = np.array([cx, ly]) - P; r = np.hypot(*q); a2 = np.arctan2(q[1], q[0]) - np.arcsin(w / r)
        a2 = np.arctan2(q[1], q[0]) - np.arcsin(w / r) * (1 if seed % 2 else -1); L = [U(1.0, 1.3), U(1.0, 1.3), U(.85, .95)]; an = [a2 + U(1.7, 2.1), a2 - U(1.7, 2.1)]
        arm = lambda a, l: rot(rect(-w, l * h, -w, w), a) + P
        return lambda d: [(1, arm(an[0], L[0])), (1, arm(an[1], L[1])), (1, arm(a2 + d / r, L[2]))], 1
    if kind.startswith('near'):                            # tip crosses a line with a wall e cells beyond the line; nearE: e=10^-E
        e = 10. ** -float(kind[4:]) * h; p = box((0, 0), U(.2, .3), U(.15, .3), U(.5, 1.1)); t = p[np.argmin(p[:, 1])]; P = np.array([cx + U(.3, .7) * h, ly])
        return lambda d: [(1, p - t + P - [0, d]), (2, rect(cx - 1.4 * h, cx + 2.3 * h, ly - e - .8 * h, ly - e))], 1
    if kind == 'shut':                                     # a tip touches a wall outside the cell it cuts
        p = box((0, 0), U(.2, .3), U(.05, .2) * h, U(1.2, 1.9)); t = p[np.argmin(p[:, 1])]; P = np.array([cx + U(.3, .7) * h, ly - U(.2, .8) * h])
        q = rect(cx - 1.4 * h, cx + 2.3 * h, P[1] - .8 * h, P[1])
        return lambda d: [(1, p - t + P + [0, max(-d, 0)]), (1, q)], 1
    if kind == 'pinch':                                    # two blunt bodies close inside a cell
        r1, r2 = U(.1, .14), U(.08, .12); P = np.array([cx + U(.3, .7) * h, ly + U(.3, .7) * h]); a = U(.3, 1.2); n = np.array([np.cos(a), np.sin(a)])
        A = disc((0, 0), r1); B = disc((0, 0), r2); i = np.argmax(A @ n); j = np.argmin(B @ n)
        return lambda d: [(1, A - A[i] + P - n * max(-d, 0)), (1, B - B[j] + P)], 1
    raise SystemExit(kind)


def J(f, mov_scale, d):
    r = {s: f(s * d) for s in (-3, -1, 1, 3)}; S = np.abs(r[1]).max()
    sj = float(np.abs((r[3] - r[1]) - (r[-1] - r[-3])).max() / S / 2 / d)
    return float(np.abs((r[1] - r[-1]) - .5 * ((r[3] - r[1]) + (r[-1] - r[-3]))).max() / S), float(np.abs(r[1] - r[-1]).max() / S), sj


if __name__ == '__main__':
    out = sys.argv[1]; N = int(sys.argv[2]); kinds = sys.argv[3].split(','); seeds = range(*map(int, sys.argv[4].split(':'))); fms = sys.argv[5].split(','); gs = [float(z) for z in sys.argv[6].split(',')]
    ds = [float(z) for z in (sys.argv[7] if len(sys.argv) > 7 else '1e-3,1e-5,1e-7').split(',')]; h = 1 / N; res = []
    kw = eval(sys.argv[8]) if len(sys.argv) > 8 else {}
    for k in kinds:
        for sd in seeds:
            b, mov = make(k, sd, N)
            for fm in fms:
                for g in (gs if fm[0] != 'P' else gs[:1]):
                    row = []
                    for d in ds:
                        try: row.append(J(lambda x: run(N, b(x), fm, g=g, mov=mov, nq=8, **kw).R[:2, :2], 1, d * h))
                        except Exception as e: row.append(('err', str(e)[:80]))
                    res.append(dict(kind=k, seed=sd, form=fm, g=g, N=N, d=ds, J=row)); print(k, sd, fm, g, ' '.join('%.1e' % r[0] if r[0] != 'err' else r[1] for r in row), '| slope jump a cell', ' '.join('%.1e' % (r[2] * h) if r[0] != 'err' else '-' for r in row), flush=True)
            json.dump(res, open(out, 'w'))
