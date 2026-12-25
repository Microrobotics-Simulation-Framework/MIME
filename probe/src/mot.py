"""motion through one event. mot.py KIND SEED0 NSC RE FORMS out.json : for each scene and form, backward Euler steps of d cells
(speed 1, viscosity 1, density RE), the event in the middle of a step; the force series is stored."""
import sys, json, time
from ev import *

def mscene(kind, rng):
    """body moving with speed 1 along s (in cells)"""
    N = 8
    if kind == 'al':                       # sides along the lattice, moving along x
        c = rng.uniform(3.3, 4.7, 2); r = rng.uniform(.8, 1.5, 2)
        return N, lambda s: [box(c[0] + s, c[1], r[0], r[1], 0., (1, 0, 0))]
    if kind.startswith('gen'):
        c = rng.uniform(3.3, 4.7, 2); r = rng.uniform(.8, 1.4, 2); a = rng.uniform(0, 2 * np.pi); th = rng.uniform(.1, 1.45)
        d = np.array([np.cos(a), np.sin(a)]); U = (*d, 0)
        if rng.integers(2): return N, lambda s: [box(*(c + s * d), r[0], r[1], th, U)]
        return N, lambda s: [ngon(*(c + s * d), r[0], 24, th, U)]
    if kind.startswith('plate'):
        c = rng.uniform(3.3, 4.7, 2); t = float(10**rng.uniform(-2, -.7)); th = rng.uniform(0, 2 * np.pi); a = rng.uniform(0, 2 * np.pi)
        if kind == 'plateal': th = rng.integers(4) * np.pi / 2; a = rng.integers(4) * np.pi / 2
        d = np.array([np.cos(a), np.sin(a)]); e = np.array([np.cos(th), np.sin(th)]); l = rng.uniform(1.6, 3.)
        if kind == 'plateal': d = np.round(d); e = np.round(e)
        return N, lambda s: [plate(c + s * d - l / 2 * e, c + s * d + l / 2 * e, t, (*d, 0))]
WANT = dict(al='cell', gen='cell', plate='pair', plateal='pair', plateend='through', gencor='corner')
def events(N, f, sg, lo=0., hi=1.):
    S = lambda s: sig(Form(N, N, f(s), **FORMS[sg])); g = np.linspace(lo, hi, 20); q = [S(s) for s in g]; ev = []
    def find(a, b, qa, qb):
        if qa == qb: return
        if b - a < 2e-10: ev.append((.5 * (a + b), name(qa, qb), qa, qb)); return
        m = .5 * (a + b); qm = S(m); find(a, m, qa, qm); find(m, b, qm, qb)
    for a, b, x, y in zip(g[:-1], g[1:], q[:-1], q[1:]): find(a, b, x, y)
    return ev
def march(N, f, xs, fm, Re, conv=True, only=None, lid=False):
    """steps at places xs (first: steady slow flow); returns forces, energies"""
    out = []; en = []; old = None
    for k, x in enumerate(xs):
        F = Form(N, N, f(x), **FORMS[fm])
        if only is not None and k and x > only[1]:            # the same place with the newborn's rows and functions left out
            for q in list(F.T):
                if q not in only[0]: F.T[q]['skip'] = 1
            F.box = [b for b in F.box if b['k'] not in F.T or 'skip' not in F.T[b['k']]]
        if old is None: F.assemble()
        else: F.assemble(re=Re / (x - xs[k - 1]), old=old, conv=Re if conv else 0.)
        F.solve(); out.append(F.force[0].tolist()); old = (F, F.u)
    return out
if __name__ == '__main__':
    kind, seed, nsc, Re, forms, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5].split(','), sys.argv[6]
    lad = [2.**-k for k in ((3, 5, 7, 9, 11) if len(sys.argv) < 8 else map(int, sys.argv[7].split(',')))]
    rng = np.random.default_rng([seed, sum(map(ord, kind))]); res = []; t0 = time.time(); n = 0
    while n < nsc:
        N, f = mscene(kind, rng); ev = events(N, f, 'P' if kind[0] != 'p' else 'R0'); x = [e[0] for e in ev]; w = WANT[kind]
        ok = [k for k in range(len(ev)) if w in ev[k][1] and all(abs(x[m] - x[k]) > .02 for m in range(len(ev)) if m != k) and (w != 'cell' or len(ev[k][3][0]) > len(ev[k][2][0]))]
        if not ok: continue
        e = ev[ok[0]]; n += 1
        for d in lad:
            K = int(min(max(.25 / d, 4), 16)); xs = [e[0] + (k + .5) * d for k in range(-K, 6)]
            r = dict(kind=kind, sc=n, seed=seed, Re=Re, d=d, s0=e[0], name=e[1], K=K, F={})
            for fm in forms:
                g, only = (fm[1:], (e[2][0], e[0])) if fm[0] == '-' else (fm, None)
                r['F'][fm] = march(N, f, xs, g, Re, only=only)
            r['F']['ctl'] = march(N, lambda s: f(s + (K + 2) * d), xs, forms[-1] if forms[-1][0] != "-" else forms[-2], Re) if d < 2e-3 else None
            res.append(r); json.dump(res, open(out, 'w'))
            print(kind, n, d, ' '.join('%s %.4f %.4f %.4f %.4f|' % (fm, *[v[K + j][0] for j in (-2, -1, 0, 1)]) for fm, v in r['F'].items() if v), '%.0f s' % (time.time() - t0), flush=True)
