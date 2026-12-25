"""python fcase.py OUT key=value ... , ... : one run each. case: a name of cases.json, or joint (two stiff parts, soft middle, bending pull), swim (the same driven by a couple), tail (stiff head, soft tail, swinging), spin (turning ellipse in a unit box)"""
import sys, json, gzip, time, numpy as np, sf, shapes as sh, law
from law import rot
D = dict(case='disc', h=1., H=.5, dt=.04, T=0., soft=-1., rhob=-1., mu=-1., rhof=1., two=1, rg=2, ring=.15, tie=1, vac=0, vol='log', el=.1, tol=1e-11, itmax=60, acc=5, ratio=1e6, ex=0, budget=3000., a=2., b=.8, w=.4, G=1., g=.25, Om=.5, tau=1.2, per=1.6, sw=.8, part=.75, damp=1, vs=1., file='cases.json')
def angle(X0, X): x, y = X0 - X0.mean(0), X - X.mean(0); return float(np.arctan2((x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).sum(), (x * y).sum()))
def spinfield(c, a, b, th):
    def start(x): r = x - c; q, z = np.cos(th), np.sin(th); y = np.stack([q * r[:, 0] + z * r[:, 1], -z * r[:, 0] + q * r[:, 1]], 1); f = np.maximum((np.sqrt((y[:, 0] / a) ** 2 + (y[:, 1] / b) ** 2) - 1) * min(a, b), 0); w = 4 * x[:, 0] * (1 - x[:, 0]) * x[:, 1] * (1 - x[:, 1]); return (w / np.maximum(f + w, 1e-300))[:, None] * np.stack([-r[:, 1], r[:, 0]], 1)
    return start
def partmass(S, k): e = S.mat == k; import scipy.sparse as sp; T = S.T[e]; m = (S.A[e] * S.rho1)[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3)); return sp.csr_matrix((m.ravel(), (np.repeat(T, 3, 1).ravel(), np.tile(T, 3).ravel())), (S.N,) * 2)
def couple(Mp, w, rm): a = np.zeros_like(rm); a[:] = rot(rm - w @ rm / w.sum()); f = Mp @ a; return f / float((a * f).sum())          # a unit couple on one part, no net force
def outer(p, c, ax):
    "start field of the strip cases"
    if p['case'] != 'tail': return sh.field([(c, 0., 0., p['Om'], p['a'] + .4, 2.5)]), None
    n = np.array([-ax[1], ax[0]]); a, b, w = p['a'], p['b'], p['w']          # the tail swings: a volume-keeping bending flow, nearly still at the head
    def psi(x): r = x - c; u, v = r @ ax, r @ n; s = np.maximum(u + w, 0); q = np.clip((np.hypot(np.maximum(abs(u) - a, 0), np.maximum(abs(v) - b, 0)) - .3) / 2.2, 0, 1); return -p['sw'] * s ** 3 / 3 / a ** 2 * (1 - q ** 3 * (10 - 15 * q + 6 * q * q))
    def st(x, e=1e-5): a_, b_ = np.array([e, 0]), np.array([0, e]); return np.stack([(psi(x + b_) - psi(x - b_)) / 2 / e, -(psi(x + a_) - psi(x - a_)) / 2 / e], 1)
    return st, None
def build(p):
    vol, el = p['vol'], p['el']; kw = dict(vol=vol, el=el); push = None; extra = lambda r: {}
    if p['case'] in ('joint', 'swim', 'tail'):
        a, b, w = p['a'], p['b'], p['w']; th = .4; c = np.array([6.03, 5.97]); box = [12., 12.]; mu = .1 if p['mu'] < 0 else p['mu']; rhob = 2. if p['rhob'] < 0 else p['rhob']; soft = 1. if p['soft'] < 0 else p['soft']; T = p['T'] or 1.6; k = dict(a=a, b=b, w=w); P = sh.outline('strip', p['H'], **k); X, Tr, bd = sh.body_mesh(P, p['H'], sh.cuts(P, p['H'], w, b)); q = X[Tr].mean(1)[:, 0]; mat = np.where(q < -w, 1, np.where(q > w, 2, 0)); mat = np.where(mat == 2, 0, mat) if p['case'] == 'tail' else mat; X = sh.turn(X, th)
        S = law.Solid(X, Tr, bd, rhob, p['G'], 1.5 * p['G'], soft, np.where(mat > 0, p['ratio'], 1.), mat, tuple(sorted(set(mat[mat > 0].tolist()))) if p['ex'] else (), **kw); S.rho1 = rhob; X0 = S.X; ax = np.array([np.cos(th), np.sin(th)]); L, R = np.unique(Tr[q < -w]), np.unique(Tr[q > w]); extra = lambda r: dict(joint=(z := r.B[0].x(), angle(X0[R], z[R]) - angle(X0[L], z[L]))[1])
        st, _ = outer(p, c, ax)
        if p['case'] == 'joint': z = X0 @ ax; F = S.M1 @ (p['g'] * (abs(z) - a / 2)[:, None] * np.array([-ax[1], ax[0]])); push = lambda r, i, rm, Q, t: F
        elif p['case'] == 'swim':
            M = [partmass(S, k) for k in (1, 2)]; ws = [np.asarray(m.sum(1)).ravel() for m in M]
            push = lambda r, i, rm, Q, t: p['tau'] * np.sin(2 * np.pi * t / p['per']) * (couple(M[1], ws[1], rm) - couple(M[0], ws[0], rm)) @ Q.T
        B = [sf.Body(S, c)]
    elif p['case'] == 'spin':
        box = [1., 1.]; c = np.array([.5, .5]); mu = 4.5e-4 if p['mu'] < 0 else p['mu']; rhob = 10. if p['rhob'] < 0 else p['rhob']; soft = 0. if p['soft'] < 0 else p['soft']; T = p['T'] or 2 * np.pi; X, Tr, bd = sh.body_mesh(sh.turn(sh.outline('ell', p['H'], a=.2, b=.12), .3), p['H']); B = [sf.Body(law.Solid(X, Tr, bd, rhob, 10., 15., soft, **kw), c)]; st = spinfield(c, .2, .12, .3)
    else:
        q = json.load(open(p['file']))[p['case']]; [b.update(v=[p['vs'] * z for z in b['v']], acc=[p['vs'] * z for z in b['acc']]) for b in q['bodies']]; box = q['box']; mu = q['mu'] if p['mu'] < 0 else p['mu']; T = p['T'] or q['T']; B = []; F = []
        for b in q['bodies']:
            P = sh.turn(sh.outline(b['kind'], p['H'], **b['kw']), b['th']); co = b.get('core'); mat = None; rig = ()
            if co: Q = sh.outline('disc', p['H'], a=co); n, m = len(P), len(Q); X, Tr, bd = sh.body_mesh(P, p['H'], (Q, np.stack([n + np.arange(m), n + (np.arange(m) + 1) % m], 1))); mat = (np.hypot(*X[Tr].mean(1).T) < co).astype(int); rig = (1,)
            else: X, Tr, bd = sh.body_mesh(P, p['H'])
            B.append(sf.Body(law.Solid(X, Tr, bd, b['rho'] if p['rhob'] < 0 else p['rhob'], b['G'], b['lam'], b['soft'] if p['soft'] < 0 else p['soft'], None if mat is None else np.where(mat > 0, p['ratio'], 1.), mat, rig if p['ex'] or mat is None else (), **kw), np.array(b['c']))); F.append(np.outer(B[-1].S.w, b['acc']))
        st = sh.field([(b['c'], *b['v'], b['Rc'], b['wide']) for b in q['bodies']]); push = (lambda r, i, rm, Q, t: F[i]) if any(np.abs(f).max() > 0 for f in F) else None
    return sf.Run(B, box, p['h'], p['dt'], p['rhof'], mu, st, int(p['two']), int(p['rg']), p['ring'], int(p['tie']), p['part'], int(p['vac']), push, p['tol'], int(p['itmax']), int(p['acc']), int(p['damp'])), T, extra
KEEP = ('dE', 'it', 'res', 'jmin', 'fit', 'vis', 'turn', 'led', 'Ee', 'kin', 'area', 'tr', 'ca', 'cover', 'Jmap', 'film', 'dtr', 'L', 'W')
def main(p):
    t0 = time.time(); stop = 'end'; r = None; out = []; J = []; n = 0
    try:
        r, T, extra = build(p); n = int(round(T / p['dt'])); P0 = sum(b.S.mass * b.V for b in r.B)
        for i in range(n):
            l = r.step(); out.append([[*b.c, *b.V, b.L / b.I(), b.th, *l['U'][3 * k:3 * k + 3]] for k, b in enumerate(r.B)]); J.append(extra(r).get('joint', 0.))
            if time.time() - t0 > p['budget']: stop = 'budget'; break
    except (sf.Stop, AssertionError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as e: stop = repr(e)[:160]
    L = r.log if r else []; k = [k for k in KEEP if L and k in L[0]]; g = lambda v: float('%.12g' % v) if isinstance(v, float) else v if not isinstance(v, (list, tuple)) else [g(x) for x in v]
    return dict(p=p, stop=stop, steps=len(L), want=n, E0=r.E0 if r else 0., r=g(out), J=g(J), log={q: g([l[q] for l in L]) for q in k}, area0=[b.S.area(0 * b.y) for b in r.B] if r else [], mass=[b.S.mass for b in r.B] if r else [], nodes=[b.S.N for b in r.B] if r else [], y=[float(abs(b.S.s * b.y).max()) for b in r.B] if r else [], seconds=time.time() - t0)
def show(o):
    p = o['p']; s = ' '.join(f'{k}={v:g}' if not isinstance(v, str) else f'{k}={v}' for k, v in p.items() if v != D[k] or k == 'case')
    if not o['steps']: return s + ' ' + o['stop']
    g = {k: np.array(v) for k, v in o['log'].items()}; E0 = o['E0'] or 1.; m = lambda k: abs(g[k]).max() / E0 if k in g else 0.
    return s + f" | {o['steps']}/{o['want']} {o['stop']} {o['seconds']:.0f}s | rise {g['dE'].max() / E0:+.1e} up {(g['dE'] > 1e-12 * E0).sum()} led {m('led'):.0e} tr {m('tr'):.0e} ca {m('ca'):.0e} turn {g['turn'].min() / E0:+.0e} {g['turn'].sum() / E0:+.0e} fit {g['fit'].min() / E0:+.0e} | it {g['it'].max()} mean {g['it'].mean():.1f} jmin {g['jmin'].min():.2f} area {np.abs(g['area'][-1] / np.array(o['area0']) - 1).max():.0e} y {max(o['y']):.0e} J {o['J'][-1]:+.6f} | " + ' ; '.join(' '.join('%.5f' % z for z in b[:6]) for b in o['r'][-1])
if __name__ == '__main__':
    res = []
    for a in ' '.join(sys.argv[2:]).split(','):
        p = dict(D)
        for q in a.split(): k, v = q.split('='); assert k in D, k; p[k] = v if k in ('case', 'vol', 'file') else float(v)
        o = main(p); res.append(o); print(show(o), flush=True)
        if sys.argv[1] != '-':
            with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(res, f)
