"""steps of the drag matrix at events: python ev.py kind form gam N seeds"""
import f2, f3, numpy as np, sys, json
def cap(rng, N, kind):
    """returns move(d in cells) -> bodies, for a pose whose event is at d = 0"""
    h = 1 / N; line = h * rng.integers(int(.35 * N), int(.7 * N) + 1)
    n = 64; x = rng.uniform(.38, .62)
    if kind in ('capdisc', 'capell', 'capbox'):
        if kind == 'capdisc': p = f2.disc((x, 0), rng.uniform(.1, .2), n, rng.uniform(0, .1))
        elif kind == 'capell': p = f2.rot(f2.disc((x, 0), rng.uniform(.13, .2), n, 0, a=rng.uniform(.06, .1)), np.array([x, 0]), rng.uniform(.1, 3))
        else: p = f2.box((x, 0), rng.uniform(.1, .18), rng.uniform(.08, .15), rng.uniform(.1, 1.4))
        sg = rng.choice([-1, 1]); y = p[:, 1].max() if sg > 0 else p[:, 1].min()
        return lambda d: [p + [0, line - y + sg * d * h]]
    if kind in ('ptdisc', 'ptell', 'ptbox'):
        c = np.array([x, rng.uniform(.4, .6)])
        if kind == 'ptdisc': p = f2.disc(c, rng.uniform(.1, .2), n, rng.uniform(0, .1))
        elif kind == 'ptell': p = f2.rot(f2.disc(c, rng.uniform(.13, .2), n, 0, a=rng.uniform(.06, .1)), c, rng.uniform(.1, 3))
        else: p = f2.box(c, rng.uniform(.1, .18), rng.uniform(.08, .15), rng.uniform(.1, 1.4))
        e = rng.integers(len(p)); a, b = p[e], p[(e + 1) % len(p)]; q = a + rng.uniform(.3, .7) * (b - a); nrm = np.array([b[1] - a[1], a[0] - b[0]]); nrm /= np.hypot(*nrm)
        q0 = np.round(q / h) * h
        return lambda d: [p + (q0 - q) + nrm * d * h]
    if kind == 'flat':
        hx, hy = rng.uniform(.08, .18, 2); sg = rng.choice([-1, 1]); return lambda d: [f2.box((x, line - sg * hy + sg * d * h), hx, hy)]
    if kind in ('plate', 'shut'):
        t = rng.choice([1e-3, .05, .3]) * h; ang = rng.choice([0, 0, 1]) * rng.uniform(-.5, .5); q = f2.box((0, 0), t / 2, .8, ang); i = q[:, 1].argmin(); q = q - q[i]
        b = f2.disc((x + rng.choice([-.2, .2]), .3), .08, n, .03); X = (np.floor(x / h) + rng.uniform(.25, .75)) * h
        return lambda d: [b, q + [X, (line if kind == 'plate' else 0) + d * h]]
    raise SystemExit(kind)
if __name__ == '__main__':
    kind, form, gam, N, s0, s1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); kw = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}; tag = json.dumps(kw)
    if kw.get('rep'):
        import rep; kw['pairtie'] = getattr(rep, kw.pop('rep'))
    if 'ft' in kw: import rep; kw['ftie'] = rep.fties(kw.pop('ft'))
    drag = f3.drag if form == 'B' or kw.get('split') else f2.drag
    ds = [1e-3, 1e-5, 1e-7, 1e-9]; rows = []
    for s in range(s0, s1):
        mv = cap(np.random.default_rng(s), N, kind); r = []
        for d in ds:
            Rp, Sp = drag(mv(d), N=N, form=form, gam=gam, **kw); Rm, Sm = drag(mv(-d), N=N, form=form, gam=gam, **kw)
            sc = np.sqrt(np.outer(Rp.diagonal(), Rp.diagonal())); r.append(float((abs(Rp - Rm) / sc).max())); last = (len(Sp.bits), len(Sm.bits), Sp.miss + Sm.miss, max(Sp.res, Sm.res))
        rows.append(r); print(kind, form, gam, N, s, ' '.join('%.1e' % v for v in r), last, flush=True)
    a = np.array(rows); print('SUM', kind, form, gam, N, tag, 'n', len(a), 'med', ' '.join('%.1e' % v for v in np.median(a, 0)), 'max9 %.1e' % a[:, 3].max(), 'under1e-8', int((a[:, 3] < 1e-8).sum()), 'steps', int(((a[:, 3] > 1.5e-6 * a[:, 0] + 1e-11)).sum()))
