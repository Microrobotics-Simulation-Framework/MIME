"""arms.  run.py win KIND SEED NSC RE FORMS DEXP R [TILT] | stat KIND SEED NSC FORMS RS | film FORMS | step KIND SEED NSC FORMS R | path SEED RE FORMS DEXP R
win: windows of small steps through events of a moving body; stat: error at rest; step: change of the force at rest over 1e-7 through a birth"""
import warnings; warnings.filterwarnings("ignore")
from mo import *
import os
bo.setng(int(os.environ.get('NGP', 7))); BIRTH = int(os.environ.get('BIRTH', 0))
class Many:      # several boxes moving together (a comb): one body motion each, forces added
    pass
def scene(kind, rng, r, tilt=0.):
    """bodies as a function of the path s (in cells of the lattice in use); unit speed"""
    N = 8 * r; c = rng.uniform(3.3, 4.7, 2); a = rng.uniform(.8, 1.5, 2); q = rng.integers(4) * np.pi / 2; d = np.round([np.cos(q), np.sin(q)]); U = (*d, 0.)
    if kind == 'side': return N, d, lambda s: [box(*(r * c + s * d), *(r * a), tilt, U)]
    if kind == 'round':              # flat sides with rounded corners (6 chords a corner)
        h = np.maximum(a, .9); q0 = .5; P = []
        for k, (sx, sy) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1))):
            for z in np.linspace(-np.pi / 2, 0, 7) + k * np.pi / 2: P.append([sx * (h[0] - q0) + q0 * np.cos(z), sy * (h[1] - q0) + q0 * np.sin(z)])
        P = np.array(P); P[np.isclose(P[:, 0], h[0]), 0] = h[0]
        return N, d, lambda s: [Body(r * (P + c) + s * d, U)]
    if kind == 'comb':
        n = 3; w = rng.uniform(.15, .3, n); y0 = c[1] - 1.2; e = np.array([-d[1], d[0]]); l = rng.uniform(.6, 1.2, n)
        def f(s):
            out = []
            for k in range(n):
                p = np.array([4., 4.]) + (k - 1) * (1.05 + .3 * (w[0] - .2)) * e + (c - 4) + 0 * d; h = np.abs(d * l[k] + e * w[k]); out.append(box(*(r * p + s * d), *(r * h), 0., U))
            return out
        return N, d, f
    g = rng.uniform(0, 2 * np.pi); d = np.array([np.cos(g), np.sin(g)]); U = (*d, 0.); th = rng.uniform(.1, 1.45)
    if kind == 'box': return N, d, lambda s: [box(*(r * c + s * d), *(r * a), th, U)]
    if kind == 'disc': return N, d, lambda s: [ngon(*(r * c + s * d), r * a[0], 32, th, U)]
    if kind == 'thin': return N, d, lambda s: [box(*(r * c + s * d), r * a[0], r * .05, th, U)]
def events(fb, lo, hi):
    """places where a corner lies on a lattice line, or a side passes over a lattice point; merged"""
    E = []; B0, B1 = fb(lo), fb(hi)
    for a, b in zip(B0, B1):
        v = (b.V[0] - a.V[0]) / (hi - lo)
        for k in range(len(a.V)):
            for ax in (0, 1):
                if abs(v[ax]) > 1e-9:
                    x0, x1 = sorted((a.V[k, ax], b.V[k, ax])); E += [(lo + (m - a.V[k, ax]) / v[ax], 'corner') for m in range(int(np.ceil(x0)), int(np.floor(x1)) + 1)]
            n = a.n[k]; vn = v @ n
            if abs(vn) < 1e-9 or min(abs(n)) < 1e-9: continue
            P = np.array([a.V[k], a.V[(k + 1) % len(a.V)], b.V[k], b.V[(k + 1) % len(a.V)]]); l, h = np.ceil(P.min(0)).astype(int), np.floor(P.max(0)).astype(int)
            for i in range(l[0], h[0] + 1):
                for j in range(l[1], h[1] + 1):
                    s = ((np.array([i, j]) - a.V[k]) @ n) / vn; t = (np.array([i, j]) - a.V[k] - s * v) @ a.t[k]
                    if 0 <= s <= hi - lo and 0 <= t <= a.l[k]: E.append((lo + s, 'pass'))
    E.sort(); out = []
    for s, w in E:
        if out and s - out[-1][0] < 1e-9: out[-1] = (out[-1][0], out[-1][1] + 1, out[-1][2] | {w})
        else: out.append((s, 1, {w}))
    return out
def aligned(b): return min(abs(b.n[0])) < 1e-12
if __name__ == '__main__':
    A = sys.argv[1:]; out = open('out/' + '-'.join(A).replace(',', '+').replace('.', 'p') + '-n%s' % os.environ.get('NGP', 7) + '.jsonl', 'w'); t0 = time.time()
    def put(**k): out.write(json.dumps(k, default=float) + '\n'); out.flush(); print(k, '%.0fs' % (time.time() - t0), flush=True)
    if A[0] == 'win':
        kind, seed, nsc, Re, forms, D, r = A[1], int(A[2]), int(A[3]), float(A[4]), A[5].split(','), [2.**-float(z) for z in A[6].split(',')], int(A[7]); tilt = float(A[8]) if len(A) > 8 else 0.
        for sc in range(nsc):
            rng = np.random.default_rng([seed, sc, sum(map(ord, kind))]); N, d, fb = scene(kind, rng, r, tilt); ev = events(fb, .3, 1.7); x = np.array([e[0] for e in ev])
            if tilt: # centre of the band in which the tilted side passes a line
                N, d, f0 = scene(kind, np.random.default_rng([seed, sc, sum(map(ord, kind))]), r, 0.); ev = events(f0, .3, 1.7); x = np.array([e[0] for e in ev])
            gap = [min([abs(x[m] - x[k]) for m in range(len(x)) if m != k] + [9]) for k in range(len(x))]; ok = [k for k in range(len(x)) if gap[k] > .02 and .4 < x[k] < 1.6]
            if kind in ('side', 'round'):    # only places where a flat side lies on a line
                ax = int(abs(d[1]) > .5); fl = [b.V[k, ax] for b in fb(0.) for k in range(len(b.V)) if abs(abs(b.n[k][ax]) - 1) < 1e-9]
                ok = [k for k in ok if min(abs((v + d[ax] * x[k]) - round(v + d[ax] * x[k])) for v in fl) < 1e-9]
                if BIRTH: tr = min(fl) if d[ax] > 0 else max(fl); ok = [k for k in ok if abs(tr + d[ax] * x[k] - round(tr + d[ax] * x[k])) < 1e-9]
            if not ok: put(kind=kind, seed=seed, sc=sc, none=1); continue
            k = ok[rng.integers(len(ok))]; s0 = x[k]; nxt = min([z for z in x if z > s0] + [s0 + .3]); ctl = .5 * (s0 + nxt)
            for dl in D:
                for fm in forms:
                    for what, c0 in (('event', s0), ('ctl', ctl)):
                        if what == 'ctl' and (tilt or r > 1 or kind in ('comb', 'disc') or abs(dl - 2.**-7) > 1e-9 or 14 * dl > nxt - s0): continue
                        pre = [z for z in (.25, .125, .0625, 2.**-6, 2.**-8, 2.**-10, 2.**-12) if z > 9 * dl]; xs = [c0 - z for z in pre] + [c0 + (m + .5) * dl for m in range(-8, 6)]
                        g = fm.strip('-'); keep = set(make(N, fb(s0 - 1e-7), g).T) if fm[0] == '-' else None
                        s1 = s0 if what == 'event' and kind in ('side', 'comb', 'round') and not tilt else None
                        if fm[0] == '-' and s1 is None: continue
                        try: F, P, inf = march(N, fb, xs, g, Re, s0=s1, keep=keep)
                        except Exception as e: put(kind=kind, seed=seed, sc=sc, r=r, Re=Re, d=dl, form=fm, what=what, err=repr(e)[:80]); continue
                        F = np.array(F) @ [*d, 0]; P = (np.array(P) @ [*d, 0]).tolist() if P else []
                        put(kind=kind, seed=seed, sc=sc, r=r, Re=Re, d=dl, form=fm, what=what, tilt=tilt, F=F[-14:].tolist(), P=P, res=inf['res'], ev=[s0, ev[k][1], sorted(ev[k][2])])
    if A[0] == 'path':
        seed, Re, forms, dl, r = int(A[1]), float(A[2]), A[3].split(','), 2.**-float(A[4]), int(A[5])
        N, d, fb = scene('side', np.random.default_rng([seed, 0, sum(map(ord, 'side'))]), r); x = [r * (.3 + k * dl) for k in range(int(round(1.25 / dl)) + 1)]
        for fm in forms: F, _, inf = march(N, fb, x, fm, Re / r); put(seed=seed, Re=Re, form=fm, d=dl, r=r, F=(np.array(F) @ [*d, 0]).tolist(), res=inf['res'])
    if A[0] == 'stat':
        kind, seed, nsc, forms = A[1], int(A[2]), int(A[3]), A[4].split(',')
        for sc in range(nsc):
            for r in map(int, A[5].split(',')):
                for fm in forms + (['ref'] if r == max(map(int, A[5].split(','))) else []):
                    q = 2 * r if fm == 'ref' else r
                    N, d, fb = scene(kind, np.random.default_rng([seed, sc, sum(map(ord, kind))]), q)
                    for g in (['Q', 'P'] if fm == 'ref' else [fm]):
                        f = make(N, fb(.3 * q), g).assemble().solve(); put(kind=kind, seed=seed, sc=sc, r=q, form=('ref' if fm == 'ref' else '') + g, F=(f.force.sum(0)[:2]).tolist(), n=len(f.ix), res=f.res)
    if A[0] == 'step':
        kind, seed, nsc, forms, r = A[1], int(A[2]), int(A[3]), A[4].split(','), int(A[5])
        for sc in range(nsc):
            rng = np.random.default_rng([seed, sc, sum(map(ord, kind))]); N, d, fb = scene(kind, rng, r); ev = events(fb, .3, 1.7); s0 = ev[rng.integers(len(ev))][0]
            for fm in forms: put(kind=kind, seed=seed, sc=sc, r=r, form=fm, F=[(make(N, fb(s0 + z), fm).assemble().solve().force.sum(0) @ [*d, 0]) for z in (-1e-3, -1e-5, -1e-7, 1e-7, 1e-5, 1e-3)])
    if A[0] == 'film':
        for g in (.3, .1, .03, .01, .003, .001):
            for fm in A[1].split(','):
                f = make(12, [box(6.1, g + .8, 4.33, .8, 0., (0, -1., 0))], fm).assemble().solve(); put(g=g, form=fm, F=f.force[0].tolist(), law=8.66**3 / g**3, res=f.res)
