# rest.py: steps and slope jumps of the steady drag at events along a straight path. Usage: rest.py SEED MODE OUT [TMAX]
# MODE: u (uniform), l (levels: random refined cells), t (two bodies, levels)
import sys, json, time, numpy as np
from b3 import *
seed, mode, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
tmax = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8
maxev = int(sys.argv[5]) if len(sys.argv) > 5 else 60
FORMS = [None if f == 'None' else f for f in sys.argv[6].split(',')] if len(sys.argv) > 6 else [None, 'bw', 'cell', 'hull', 'iv']
rng = np.random.default_rng(seed)
N = 8
k = int(rng.integers(3, 7)); r = rng.uniform(0.45, 0.75); ang0 = rng.uniform(0, 360)
a = np.sort(rng.uniform(0, 2 * np.pi, k)) if seed % 2 else 2 * np.pi * np.arange(k) / k
a = a + np.radians(ang0)
if seed % 2:   # keep it convex and not degenerate: spread the angles
    a = np.radians(ang0) + 2 * np.pi * (np.arange(k) + rng.uniform(-0.25, 0.25, k)) / k
th = rng.uniform(0, 2 * np.pi); U = np.array([np.cos(th), np.sin(th)]); c0 = -U * tmax / 2 + rng.uniform(-0.1, 0.1, 2)
if mode == 't': r = 0.3 + (r - 0.45) * 0.5   # the pair must stay clear of the box
V0 = np.stack([r * np.cos(a), r * np.sin(a)], 1)
refine = [] if mode == 'u' else [(i, j) for i in range(1, 7) for j in range(1, 7) if rng.uniform() < 0.5]
fixed = []
if mode == 't':
    # a second body beside the first, gap 0.15 to 0.6 of a cell at closest approach
    nrm = np.array([-U[1], U[0]]); gap = rng.uniform(0.15, 0.6) * 0.5; r2 = rng.uniform(0.2, 0.3)
    cm = c0 + U * tmax / 2 + nrm * (r + gap + r2 * np.cos(np.pi / 4))
    cm = cm - U * tmax / 2; a2 = np.degrees(th) + 45 + rng.uniform(-10, 10)
    fixed = [(cm, r2, a2)]   # the second body moves WITH the first (one rigid pair): the lift is then exact
MV = [0, 1] if mode == 't' else 0
NG = 9 if mode == 't' else 8
def bodies(t):
    return [dict(f=polygon(V0 + c0 + U * t))] + [dict(f=regular(c_[0] + U[0] * t, c_[1] + U[1] * t, r_, 4, a_)) for c_, r_, a_ in fixed]
def sig(t):
    m = Model(N, bodies(t), refine=refine, geo=True)
    V = V0 + c0 + U * t
    vc = tuple((int(np.floor((p[0] + 2) / 0.25)), int(np.floor((p[1] + 2) / 0.25))) for p in V)
    return (frozenset(m.Z), frozenset((fk, len(F['bits'])) for fk, F in m.faces.items()), vc)
def kind(a, b):
    ks = []
    if a[0] != b[0]: ks.append('birth' if len(b[0] - a[0]) else 'death')
    fa, fb = dict(a[1]), dict(b[1])
    if set(fa) != set(fb): ks.append('face+' if len(set(fb) - set(fa)) else 'face-')
    com = set(fa) & set(fb)
    if any(fa[f] != fb[f] for f in com): ks.append('bits+' if sum(fb[f] - fa[f] for f in com) > 0 else 'bits-')
    if a[2] != b[2]: ks.append('vertex')
    return '/'.join(ks)
def drag(t, form, diag=False):
    m = Model(N, bodies(t), refine=refine, form=form, mv=MV, ng=NG)
    o = m.solve(U=U, diag=diag)
    o['D'] = o['diss']; o['rowmis'] = m.rowmis; o['hang'] = sum(F['hanging'] for F in m.faces.values()); o['nf'] = len(m.faces)
    return o
t0 = time.time()
ts = np.linspace(0, tmax, int(tmax / 0.004) + 1)
sg = [sig(t) for t in ts]
ev = []
for i in range(len(ts) - 1):
    if sg[i] != sg[i + 1]:
        lo, hi, slo, shi = ts[i], ts[i + 1], sg[i], sg[i + 1]
        # more than one event may hide here: take the first one from the left
        for _ in range(60):
            mid = (lo + hi) / 2; sm = sig(mid)
            if sm == slo: lo = mid
            else: hi, shi = mid, sm
            if hi - lo < 2e-14: break
        ev.append((0.5 * (lo + hi), kind(slo, shi), hi < ts[i + 1] - 1e-9 and shi != sg[i + 1]))
tt = np.array([e[0] for e in ev])
fo = open(out, 'w')
fo.write(json.dumps(dict(head=1, seed=seed, mode=mode, k=k, r=r, nref=len(refine), nev=len(ev), U=U.tolist())) + '\n')
if len(ev) > maxev:
    pick = sorted(rng.choice(len(ev), maxev, replace=False).tolist())
else: pick = range(len(ev))
for q in pick:
    te, kd, multi = ev[q]
    near = np.min(np.abs(np.delete(tt, q) - te)) if len(tt) > 1 else 1.0
    rec = dict(t=te, kind=kd, multi=bool(multi), near=float(near))
    for form in FORMS:
        d = {}
        ss = (1e-6, 1e-5, 1e-4, 1e-3) if form in (None, 'bw', 'iv', 'bn') else (1e-6,)
        pts = [(q_ * s) for s in ss for q_ in (-2, -1, 1, 2)] + [-1e-8]
        if form in (None, 'bw', 'iv', 'bn'): pts += [-1e-2, 1e-2]
        d['off'] = pts + [1e-8]
        d['D'] = [drag(te + p_, form)['D'] for p_ in pts]
        Dp = drag(te + 1e-8, form, diag=form in (None, 'bw'))
        d['D'].append(Dp['D']); d['n'] = Dp['n']; d['rowmis'] = Dp['rowmis']; d['hang'] = Dp['hang']; d['nf'] = Dp['nf']
        for kk in ('condA', 'condS', 'rowval', 'rowarg'):
            if kk in Dp: d[kk] = Dp[kk]
        rec[str(form)] = d
    fo.write(json.dumps(rec) + '\n'); fo.flush()
fo.write(json.dumps(dict(done=1, secs=time.time() - t0)) + '\n')
