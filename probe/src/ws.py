"""ws.py: held-out flat cases for the cut form, three forms side by side, and the balance of every function's flux. python ws.py OUT suite=... i=..."""
import sys, json, os, time, traceback, numpy as np
import sec, cases, form, run
SEED = 5820417739
FORMS = dict(P=(0, 'plain'), S=(1, 'room'), W=(1, 'whole'))
KEEP = {}
class Form(form.Form):
    def __init__(s, *a, **k): super().__init__(*a, **k); KEEP['F'] = s
class Fm_(object): pass
rng = lambda *k: np.random.default_rng([SEED, *k])
u = lambda g, a, b: float(g.uniform(a, b))
def tags(X, Y, boxes):
    """tensor lines and a tag table from boxes (x0, x1, y0, y1, tag); a later box wins"""
    xs, ys = sorted(set(X + [b[i] for b in boxes for i in (0, 1)])), sorted(set(Y + [b[i] for b in boxes for i in (2, 3)])); T = np.zeros((len(xs) - 1, len(ys) - 1), int)
    for a, b, c, d, t in boxes: T[np.ix_([a <= x < b for x in xs[:-1]], [c <= y < d for y in ys[:-1]])] = t
    return np.array(xs), np.array(ys), T
def ring(q, f):
    """round body r0 (tag 1), held thin ring at r1 of thickness t, outer round body or wall r2 (tag 2); polygons of n sides, ring wavy by am"""
    n = q['n']; th = np.linspace(0, 2 * np.pi, n + 1) + .1234
    if q.get('noring'): return ov(q, f, th, n)
    r = [q['r0'], q['r1'], q['r1'] + q['t'], q['r2']]; tab = np.zeros((3, n), int); tab[1] = -1
    def g(k, t):
        k = int(k); w = 1 + (q['am'] * np.cos(2 * t) if k in (1, 2) else 0); c = q['ec'] if k == 0 else (0., 0.); return f(c[0] + r[k] * w * np.cos(t), c[1] + r[k] * w * np.sin(t))
    fl = sec.Fluid([0, 1, 2, 3], th, tab, g, per=True); c = np.array(f(0, 0)); e = np.array(f(*q['ec'])); m = (fl.wall[:, :2] + fl.wall[:, 2:]) / 2; fl.wt[:] = np.where(np.hypot(*(m - e).T) < q['r0'] * 1.0001, 1, np.where(np.hypot(*(m - c).T) > .97 * q['r2'], 2, -1)); return fl
def ov(q, f, th, n):
    """oval body in a round tube, no thin wall"""
    def g(k, t): return f(q['ec'][0] + q['r0'] * np.cos(t), q['ec'][1] + q['r0'] * q['el'] * np.sin(t)) if int(k) == 0 else f(q['r2'] * np.cos(t), q['r2'] * np.sin(t))
    fl = sec.Fluid([0, 1], th, np.zeros((1, n), int), g, per=True); c = np.array(f(0, 0)); m = (fl.wall[:, :2] + fl.wall[:, 2:]) / 2; fl.wt[:] = np.where(np.hypot(*(m - c).T) > .97 * q['r2'], -1, 1); return fl
def make(q):
    f = cases.turn(q['phi'], q['off']); h0, L = q['h0'], int(q['L']); base = int(q.get('Lall', 0))
    if q['shape'] == 'boxes': X, Y, T = tags(q['X'], q['Y'], q['boxes']); fl = sec.Fluid(X, Y, T, f)
    else: fl = ring(q, f)
    feat = [(cases.seglist([[*f(*p), *f(*p)] for p in P]), Lf) for P, Lf in q.get('feat', []) if len(P)]
    mo = [tuple(m) for m in q['motions']]; cen = f(*q.get('cen', (0., 0.)))
    if 'rand' in q: tab = np.random.default_rng([SEED, 99, q['rand']]); keys = {}; draw = lambda *c: keys.setdefault(c, float(tab.random()))
    want = lambda k, x, y, h: ('rand' in q and k < L and draw(k, round(x / h), round(y / h)) < .45) or k < base or any(k < Lf and (sec.distseg(x, y, h, Q) < q.get('grade', 1.) * h).any() for Q, Lf in feat)
    lo = np.min([p.min(0) for p in fl.poly], 0); hi = np.max([p.max(0) for p in fl.poly], 0); org = np.floor((lo + 1e-9) / h0) * h0; n0 = int(np.ceil((hi - org).max() / h0 + 1e-9)); cu = sec.Cuts(fl, org, h0, n0, max(L, base), want, bool(q['split'])); cu.lk = q.get('lk', h0); cu.f = f; cu.phi = q['phi']; cu.off = np.array(q['off']); return fl, cu, mo, cen
class Cases: make = staticmethod(make)
run.cases = Cases
def balance(Fm):
    """the mean rows as assembled, summed over all leaves of each connected set of fluid: what a function gives to nobody, over what it gives in all"""
    import scipy.sparse as sp
    nl = Fm.M.nc; o = np.linalg.solve(Fm.Mm.transpose(0, 2, 1), np.tile(np.eye(4)[:, :1], (nl, 1, 1)))[:, :, 0]; R = (sp.csr_matrix((o.ravel(), (np.repeat(np.arange(nl), 4), np.arange(4 * nl))), (nl, 4 * nl)) @ Fm.B).tocsr(); s = np.zeros(R.shape[1])
    P = sp.csr_matrix((np.ones(nl), (Fm.sets, np.arange(nl))), (Fm.sets.max() + 1, nl)); s = abs(P @ R).max(0).toarray().ravel(); t = np.asarray(abs(R).sum(0)).ravel(); big = t > 1e-13 * t.max(); e = np.where(big, s / np.where(t > 0, t, 1), 0); G = np.einsum('cj,cjn->cn', o, Fm.G.reshape(nl, 4, -1)); j = int(np.argmax(e)); C = R.tocsc()[:, j]; S = Fm.S; lf = Fm.leaf_of
    return dict(worst=float(e.max()), over14=int((e > 1e-14).sum()), over11=int((e > 1e-11).sum()), small=int((~big).sum()), scaled=float(s.max() / t.max()), n=len(e), G=float((abs(P @ G) / np.maximum(abs(G).sum(0), 1e-300)).max()), where=[(int(S.lv[lf[i]]), float(S.vol[lf[i]] / (S.h0 / 2.**S.lv[lf[i]])**3), float(v)) for i, v in zip(C.indices[:12], C.data[:12])] if e.max() > 1e-14 else [])
def one(q, solve=True):
    run.form.Form = Form; KEEP.clear(); t = time.time()
    try:
        if solve: o = run.go(q, lambda *a: None); o['zg'] = {**o['zg'], 'hist': o['zg'].get('hist', [])[-3:], 'least': min((h[0] for h in o['zg'].get('hist', []) if np.isfinite(h[0])), default=None)}
        else: fl, cu, mo, cen = make(q); S = form.Lattice(cu); Fm = Form(S, mo, q['lift'], int(q.get('ng', 4)), int(q.get('nq', 8)), cen); o = dict(q=q, leaves=Fm.M.nc, n=Fm.n, flat=cu.n, levels=np.bincount(cu.k).tolist(), two_bits=int((cu.bits > 1).sum()), both_rooms=int(cu.both), face_lost=cu.lost, net=Fm.net, sets=int(S.set.max() + 1))
        o['bal'] = balance(KEEP['F']); cu = KEEP['F'].S.cu; b = np.zeros(cu.n, bool); c = {}
        for e in range(cu.n): c.setdefault((int(cu.k[e]), *cu.I[e]), []).append(e)
        o['mixed'] = sum(1 for *_, e, f in cu.face if cu.k[e] != cu.k[f] and max(len(c[int(cu.k[x]), *cu.I[x]]) for x in (e, f)) > 1)                       # wet sides between two sizes, at a cell with several bits
        co = [set() for _ in range(cu.n)]; [co[e if cu.k[e] > cu.k[f] else f].add(int(f if cu.k[e] > cu.k[f] else e)) for *_, e, f in cu.face if cu.k[e] != cu.k[f]]; m = lambda e: len(c[int(cu.k[e]), *cu.I[e]]) > 1
        o['two_coarse'] = sum(1 for s_ in co if len(s_) > 1 and any(map(m, s_)))                                  # fine cells beside two or more coarse ones, one of them with several bits
        o['least'] = float((cu.area * 4.**cu.k / cu.h0**2).min())
    except Exception as e: traceback.print_exc(); o = dict(q=q, error=repr(e)[:300])
    o['sec'] = time.time() - t; return o
def tip3(boxes, lv): return [p for a, b, c, d in boxes for p in ((a, c), (a, d), (b, c), (b, d))]
def suite(nm, i):
    """list of (label, q without lattice and form)"""
    g = rng(['wall', 'thin', 'tip', 'thick', 'par', 'bal', 'hole'].index(nm), i); R = lambda a, b: u(g, a, b)
    if nm in ('wall', 'hole'):
        t = .125 * 10**R(np.log10(1e-6), np.log10(2)) if nm == 'wall' else 10**R(-4, -2)
        off = [R(0, 1), R(0, 1)]; phi = 0. if i % 3 == 0 else R(-1.5, 1.5)
        if i % 3 == 2 and nm == 'wall': return dict(shape='ring', n=48, r0=R(.2, .35), r1=R(.55, .7), t=t, r2=1.1, am=R(0, .12), ec=[R(-.12, .12), R(-.12, .12)], phi=phi, off=off, t_leaf=t / .125, motions=[(1, 0), (1, 1), (1, 3), (2, 0), (2, 1)])
        w = R(.8, 1.2); a, b = R(.15, .25), R(w - .3, w - .15) - .1; c, d = R(.15, .3), R(.6, .8); B = [[a, b, c, d, 1], [w + t + .1 + R(.05, .2), w + t + R(.45, .7), R(.2, .35), R(.55, .8), 2]]; hole = R(.05, .3); B.append([w, w + t, 0. if nm == 'wall' else hole, 1., -1]); return dict(shape='boxes', X=[0., w + t + .85], Y=[0., 1.], boxes=B, phi=phi, off=off, t_leaf=t / .125, hole=hole, motions=[(1, 0), (1, 1), (2, 0), (2, 1)])
    if nm in ('thin', 'tip', 'par', 'bal'):
        t = .125 * 10**R(-6, np.log10(.5)) if nm != 'tip' else .125 * 10**R(-3, np.log10(.16)); l = R(.55, .95); X1, Y1 = R(1.25, 1.55), R(1.25, 1.55); a = R(.15, X1 - l - .15); y = R(.45, Y1 - .45); B = [[a, a + l, y, y + t, 1]]; k = 'plate'
        if nm in ('thin', 'bal') and i % 4 == 2: s = R(.2, .35); x = a + R(.25, .75) * l; B.append([x, x + t, y + t / 2, y + t + s, 1]); k = 'T'               # an arm across, as thin
        if nm in ('thin', 'bal') and i % 4 == 3: k = 'by a wall'; B = [[a, a + l, y, y + t, 1], [a + R(.1, .3), a + l - .1, Y1 - .3, Y1 - .15, -1]]
        q = dict(shape='boxes', kind=k, X=[0., X1], Y=[0., Y1], boxes=B, phi=0. if i % 5 == 0 else R(-1.5, 1.5), off=[R(0, 1), R(0, 1)], cen=(a + l / 2, y + t / 2), t_leaf=t / .125, motions=[(1, 0), (1, 1), (1, 2), (1, 3)], tips=[(a, y + t / 2), (a + l, y + t / 2)] + ([(x, y + t + s)] if k == 'T' else []))
        if nm == 'tip':                                                         # far end's leading corner on the line x = X
            q['phi'] = 0. if i % 2 == 0 else R(.05, .6) * (1 if g.random() < .5 else -1); X = 1. + .125 * int(g.integers(0, 4)); c, s = np.cos(q['phi']), np.sin(q['phi']); q['line'] = X; q['corner'] = max(c * (a + l) - s * yy for yy in (y, y + t))
        if nm == 'par': q.update(phi=0., off=[R(0, 1), R(0, 1)])
        if nm == 'bal': q['pts'] = [[a + R(.1, .9) * l, y + t / 2 + (1 if g.random() < .5 else -1) * R(.05, .3)] for _ in range(2)]
        return q
    if nm == 'thick':
        off = [R(0, 1), R(0, 1)]; phi = R(-1.5, 1.5)
        if i % 2: return dict(shape='ring', noring=1, n=48, r0=R(.26, .42), el=R(.75, 1.), r2=.8, ec=[R(-.1, .1), R(-.1, .1)], phi=phi, off=off, cen=(0., 0.), motions=[(1, 0), (1, 1), (1, 2), (1, 3)])
        X1, Y1 = R(1.25, 1.5), R(1.25, 1.5); a, b = R(.3, .4), R(.3, .4); return dict(shape='boxes', X=[0., X1], Y=[0., Y1], boxes=[[a, a + R(.35, .5), b, b + R(.35, .5), 1]], phi=phi, off=off, cen=(X1 / 2, Y1 / 2), motions=[(1, 0), (1, 1), (1, 2), (1, 3)])
def shrink(q, s):
    q = dict(q, scale=s); m = lambda v: [m(x) for x in v] if isinstance(v, (list, tuple)) else v * s
    for k in ('X', 'Y', 'off', 'cen', 'tips', 'r0', 'r1', 'r2', 'ec', 't'):
        if k in q: q[k] = m(q[k])
    if 'boxes' in q: q['boxes'] = [m(b[:4]) + [b[4]] for b in q['boxes']]
    return q
def arm(nm, i, lat, forms, **k):
    out = []; q0 = suite(nm, i); q0.update(k)
    for lt in lat:
        for fm in forms:
            sp_, lift = FORMS[fm]; q = dict(q0, split=sp_, lift=lift, form=fm, lat=lt, arms='zg', suite=nm, i=i, ng=k.get('ng', 10), nq=k.get('nq', 16))
            if nm in ('wall', 'hole', 'tip', 'thick', 'par'): q.update(h0=.25 / 2**lt, L=1, Lall=1)
            if nm == 'thin': q.update(h0=.25 / 2**lt, L=3, Lall=1, feat=[[q0['tips'], 3]])
            if lt == 2 and nm == 'tip': q.update(h0=.125, L=2, Lall=2, lk=.0625)                      # finest: leaves 1 / 32, weight's length two leaves as on the coarser ones
            if lt == 3 and nm == 'thin': q.update(h0=.125, L=4, Lall=2, lk=.0625, grade=.5, feat=[[q0['tips'], 4]])
            if lt == 2 and nm in ('thin', 'thick'): q = shrink(q, .75); q.update(h0=.125, L=2, Lall=2, lk=.0625)          # leaves 1 / 24 of the unshrunk shape (lattice lines must be binary numbers)
            if lt == 2 and nm == 'thin': q.update(L=4, grade=.5, feat=[[q['tips'], 4]])
            if nm == 'bal': q.update(h0=.25, L=1 + lt, Lall=0, **(dict(rand=i) if i % 2 else dict(feat=[[q0['pts'], 1 + lt]])))
            if nm == 'tip' and k.get('graded'): q.update(h0=.25, L=1 + lt, Lall=1, feat=[[q0['tips'][1:], 1 + lt]])
            if nm == 'tip':
                for sg in (-1, 1): p = dict(q, eps=k.get('eps', 1e-9), off=[q0['line'] - q0['corner'] + sg * k.get('eps', 1e-9), q0['off'][1]], side=sg); out.append(p)
            elif nm == 'par':
                for d in k.get('gaps', (1e-9, 1e-7, 1e-5, 1e-3)): p = dict(q, gap=d); p['off'] = [.25 + d if i % 2 == 0 else .3137, (.25 + d if i % 2 else .3137) - (q0['boxes'][0][3] if k.get('face') else 0.)]; out.append(p)
            else: out.append(q)
    return out
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); a = dict(t.split('=') for t in sys.argv[2:]); nm = a.pop('suite'); idx = eval(a.pop('i')); lat = eval(a.pop('lat', '(0,)')); forms = a.pop('forms', 'PSW'); k = {x: eval(v) for x, v in a.items()}; out = []
    plant = k.pop('plant', 0)
    if plant: w = form.LW[1]; form.LW[1] = (w[0], w[1], w[2] + plant)            # control: one hanging weight off
    for i in idx if hasattr(idx, '__iter__') else [idx]:
        for q in arm(nm, i, lat, forms, **k):
            o = one(q, nm != 'bal'); out.append(o); s = o.get('zg', {}); print(nm, i, q['form'], q['lat'], q.get('side', q.get('gap', '')), 't/leaf %.1e' % q.get('t_leaf', 0), 'n', o.get('n'), 'two', o.get('two_bits'), 'both', o.get('both_rooms'), 'steps', s.get('steps8'), s.get('steps10'), 'bal %.0e' % o['bal']['worst'] if 'bal' in o else '', o.get('mixed'), o.get('two_coarse'), '%.0fs %.1fG' % (o['sec'], o.get('rss_gib', 0)), o.get('error', ''), '\n  ', np.diag(np.array(o['D']) / o['per']) if 'D' in o else '', flush=True); json.dump(out, open('out/%s.json' % sys.argv[1], 'w'))
