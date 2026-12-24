"""run.py <out> <case> <arms a/b> key=val ... pose ...
case: film:<g> (block 8 x 6, sharp corners, over the wall) | ell:<g> (the block near the corner of two walls) | any case of drv.case_of
pose: ox:oy:a | C<x>,<y>,<a>: a lattice line at angle a through the world point, the vertex .37 back along it | any pose of drv.pose_of
keys: L tol ng nolu eig"""
import sys, json, time, numpy as np, drv, lw, bz, bench_cases as bc
def case_of(n):
    k, *z = n.split(':')
    if k in ('film', 'ell'):
        g = float(z[0]); P = bc.fillet([(-4, -3), (4, -3), (4, 3), (-4, 3)], [0., 0., 0., 0.]); P = [v for v in P if v[0] == 'l']; x = 0. if k == 'film' else -14 + g
        return dict(bc.CASES['C1.g0.01'], poses={}, bodies=[bc.Pieces(P, (x, 3 + g), 0.)]), (lambda p, X, hp: np.zeros(len(X), bool))
    if k == 'comb':                                                            # a block with three straight slots from below, 4.5 deep: width z[0] at x = 0, width z[1] at x = -.75 and .75 (walls between them thinner than a cell)
        w, v = float(z[0]) / 2, float(z[1]) / 2; lo = -4.5; P = [(-4, lo)]
        for x, q in ((-.75, v), (0., w), (.75, v)): P += [(x - q, lo), (x - q, 0), (x + q, 0), (x + q, lo)]
        P = bc.fillet(P + [(4, lo), (4, 3), (-4, 3)], [1.] + [0.] * 12 + [1., 1., 1.]); P = [q for q in P if not (q[0] == 'a' and q[2] == 0)]; return dict(bc.CASES['C1.g0.01'], poses={}, bodies=[drv.Slot(P, (0, 9), 0.)]), (lambda p, X, hp: np.zeros(len(X), bool))
    if k == 'arc':                                                             # a block whose lower side is a shallow arc of radius z[1], 8 long, z[0] over the wall at x = 0
        g, R = float(z[0]), float(z[1]); f = np.arcsin(4 / R); y = R - np.sqrt(R * R - 16); P = [('a', (0, R), R, -np.pi / 2 - f, -np.pi / 2 + f, 1), ('l', (4, y), (4, 6)), ('l', (4, 6), (-4, 6)), ('l', (-4, 6), (-4, y))]
        return dict(bc.CASES['C1.g0.01'], poses={}, bodies=[bc.Pieces(P, (0., g), 0.)]), (lambda p, X, hp: np.zeros(len(X), bool))
    c, sp, _ = drv.case_of(n); return c, sp
def loads(n):
    """body forces only the thin region feels: o: along it, odd across; d: across it, odd across, on one unit of length. -> functions, leading-order value of o"""
    k, *z = n.split(':'); w = float(z[0]) if z else 0.
    def mk(t, on1, on2, along):
        def f(e, on): return lambda X: np.where(on(X) & (t(X) > 0) & (t(X) < 1), 2 * t(X) - 1, 0.)[:, None] * np.array(e, float)
        a = (1, 0) if along == 0 else (0, 1); return [f(a, on1), f(a[::-1], on2)]
    if k in ('film', 'ell'): x0, x1 = (-3, 3) if k == 'film' else (-16, -11); return mk(lambda X: X[:, 1] / w, lambda X: (X[:, 0] > x0) & (X[:, 0] < x1), lambda X: (X[:, 0] > x0) & (X[:, 0] < x0 + 1), 0), w ** 3 * (x1 - x0) / 180
    if k == 'arc': R = float(z[1]); h = lambda X: w + X[:, 0] ** 2 / (R + np.sqrt(np.maximum(R * R - X[:, 0] ** 2, 0))); return mk(lambda X: X[:, 1] / h(X), lambda X: abs(X[:, 0]) < 3, lambda X: abs(X[:, 0]) < .5, 0), None
    if k in ('slot', 'comb'): d = float(z[1]) if k == 'slot' else 4.5; e = min(.5, d / 2); return mk(lambda X: X[:, 0] / w + .5, lambda X: (X[:, 1] > 9 - d + e) & (X[:, 1] < 9), lambda X: (X[:, 1] > 9 - d + e) & (X[:, 1] < 9 - d + e + 1) & (X[:, 1] < 9), 1), w ** 3 * (d - e) / 180
    if k == 'notch': b = lambda X: np.maximum(w * (9 - X[:, 1]) / 3, 1e-300); return mk(lambda X: X[:, 0] / (2 * b(X)) + .5, lambda X: (X[:, 1] > 7) & (X[:, 1] < 9), lambda X: (X[:, 1] > 8) & (X[:, 1] < 9), 1), (2 * w / 3) ** 3 * 4 / 180
    return [], None
def refs(n):
    k, *z = n.split(':'); g = float(z[0]) if z else 0.; return dict(film=512 / g ** 3, ell=(32 * 960 / 14 - 1024) / g ** 3).get(k) if g else None
def pose_of(a, case):
    if a[0] == 'C': x, y, t = (float(v) for v in a[1:].split(',')); c, i = np.cos(t), np.sin(t); x, y = x - .37 * c, y - .37 * i; return float((x * c + y * i) % 1.), float((-x * i + y * c) % 1.), t
    return drv.pose_of(a, case, 1.)
def one(out, cid, arms, a, L=0, tol=1e-4, ng=10, nolu=0, eig=1, stop=1e-10):
    t0 = time.time(); case, spl = case_of(cid); p = lw.LW(case, 1., pose_of(a, case), spl, int(L), tol, int(ng)); U = bz.twists(p); fs, ro = loads(cid)
    for arm in ['BK' + q if len(q) == 1 else q for q in arms.split('/')]:
        t = time.time(); o = dict(case=cid, pose=a, arm=arm, L=int(L), tol=tol, ng=int(ng)); p.assemble(arm); F = lw.loadvec(p, fs) if fs else np.zeros((p.ns, 0)); o.update(ns=p.ns, nleaf=p.nleaf, tiny=float(p.pc.min()), nstack=getattr(p, 'nstack', 0), nlat=getattr(p, 'nlat', 0), bigst=getattr(p, 'bigst', 1), rowmin=p.rowmin, stat=getattr(p, 'stat', None) if arm[2:] in 'QORT' else None, ref_sq=refs(cid), ref_o=ro)
        s = [q for q in p.shp if q[2] == q[2]]; o['eig'] = min(s, key=lambda q: q[2])[2:3][0] if s else None; o['eigpiece'] = min(s, key=lambda q: q[2])[0] if s else None; o['pay'] = min((q[3] for q in s), default=None); o['payn'], o['paynpiece'], o['paynasp'] = lw.paid(p)
        if not nolu:
            try: o.update(lw.lu(p, U, F, bool(eig)))
            except Exception as e: o['lu_err'] = repr(e)[:120]
        try: o.update(lw.spd(p, U, F, stop=stop))
        except Exception as e: o['spd_err'] = repr(e)[:120]
        o['sec'] = round(time.time() - t); open(out, 'a').write(json.dumps(o) + '\n'); show(o)
    return p
def show(o):
    f = lambda v: '-' if v is None else '%.1e' % v; r = [None] * 9; q = o.get('spd', o.get('lu', r)); l = o.get('lu', r); d = lambda a, b: '-' if a is None or not b else '%+.1e' % (a / b - 1)
    print(o['case'], o['pose'], o['arm'], '| sq', q[1], 'vs lubr', d(q[1], o['ref_sq']), '| o vs lead', d(q[3], o['ref_o']) if len(q) > 3 else '-', '| spd/lu', [d(a, b) for a, b in zip(q, l)], '| piv', f(o.get('piv')), 'passes', o.get('passes'), o.get('ok'), 'coef', f(o.get('coef')), '| lamK', f(o.get('lamK')), 'lamS', f(o.get('lamS')), '| own', f(o['eig']), 'paym', f(o['pay']), 'payn', f(o['payn']), '| stacks', o['nstack'], 'lat', o['nlat'], 'rowmin', f(o['rowmin']), o.get('lu_err', ''), o.get('spd_err', ''), o['sec'], 's', flush=True)
if __name__ == '__main__':
    out, cid, arms = sys.argv[1:4]; kw = {}
    for a in sys.argv[4:]:
        if '=' in a: k, v = a.split('='); kw[k] = float(v)
        else:
            for c in cid.split('+'):                                               # several cases: a+b+c;  H in a pose: half the film's width, G: the width
                g = float(c.split(':')[1]); b = a.replace('H', repr(g / 2)).replace('G', repr(g))
                try: one(out, c, arms, b, **kw)
                except Exception as e: import traceback; traceback.print_exc(limit=5); open(out, 'a').write(json.dumps(dict(error=repr(e)[:200], case=c, pose=b, arm=arms)) + '\n')
