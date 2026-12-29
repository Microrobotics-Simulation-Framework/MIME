"""Drawn scenes: bodies turned about any axis near walls, in corners, in pairs. Name: KIND-SEED. Free of any mesh."""
import numpy as np, scene3 as sc
R = sc.ROOM
KIND = ['floorblock', 'floorsheet', 'sideblock', 'cornerblock', 'cornersheet', 'midsheet', 'pair', 'pairone', 'blocksheet', 'ghosttilt', 'wallpair', 'rigidfloor', 'dfloor', 'dcorner', 'dpair', 'dghost', 'dsheet']
def pts(b, m=2): g = np.stack(np.meshgrid(*[np.linspace(-1, 1, m)] * 3, indexing='ij'), -1).reshape(-1, 3); g = g[np.abs(g).max(1) == 1]; return sc.place(b, g * np.array(b['half']))
def out(b, x): y = (x - np.array(b['c'])) @ np.array(b['Q']); return np.sqrt((np.maximum(np.abs(y) - np.array(b['half']), 0)**2).sum(-1))
def near(a, b): return min(out(a, pts(b, 41)).min(), out(b, pts(a, 41)).min())
def towall(b, k, side, gap): v = pts(b)[:, k]; b['c'][k] += (gap - v.min()) if side < 0 else (R[k] - gap - v.max())
def onto(a, b, k, gap):                            # slide b along +k until it is gap away from a
    lo, hi = a['c'][k], a['c'][k] + 4.
    for _ in range(40):
        m = (lo + hi) / 2; b['c'][k] = m; lo, hi = (lo, m) if near(a, b) > gap else (m, hi)
def pair_loads(a, b):
    L = {f'{n}_{q["name"]}': [sc.part(q, f)] for q in (a, b) for n, f in (('x', (1, 0, 0)), ('z', (0, 0, 1)))}
    L['squeeze'] = [sc.part(a, (0, 0, 1)), sc.part(b, (0, 0, -1))]; L['slide'] = [sc.part(a, (1, 0, 0)), sc.part(b, (-1, 0, 0))]; L['shear_low'] = [sc.part(a, A=sc.AS['shear_xz'])]; L['stretch_high'] = [sc.part(b, A=sc.AS['stretch_z'])]; return L
def draw(kind, seed):
    r = np.random.default_rng([seed, KIND.index(kind)]); u = lambda a, b: round(float(r.uniform(a, b)), 3); al = int(r.choice([1000, 10000])) if kind[0] == 'd' else 0; ratio = lambda: round(float(10 ** r.uniform(.3, 4)), 1); gap = lambda a=.05, b=.3: round(float(np.exp(r.uniform(np.log(a), np.log(b)))), 3); sg = lambda: int(r.choice([-1, 1]))
    ax = r.normal(size=3); t = u(.1, .4); H = (u(.8, 1.1), u(.6, .9), u(.4, .6)); c = [u(3.6, 4.4), u(2.8, 3.2), u(2.8, 3.2)]; al_ = al; stack = 2
    blk = lambda n, c, H=H, q=None: sc.box(n, ratio() if q is None else q, c, H, sc.about(ax if n != 'high' else r.normal(size=3), t)); info = ''
    sheet = lambda: sc.box('sheet', ratio(), c, (u(1.4, 1.8), u(1.1, 1.4), u(.05, .12) / 2), sc.about((ax[0], ax[1], .3 * ax[2]), u(.05, .2)))
    if kind in ('floorblock', 'dfloor', 'rigidfloor'): b = blk('block', c, q='rigid' if kind[0] == 'r' else None); g = gap(); towall(b, 2, -1, g); B = [b]; L = sc.block_loads(b) if kind[0] != 'r' else sc.rigid_loads(b); info = 'gap %g' % g
    elif kind == 'sideblock': b = blk('block', c); k = int(r.integers(2)); g, s = gap(), sg(); towall(b, k, s, g); B = [b]; L = sc.block_loads(b); info = 'wall %d side %d gap %g' % (k, s, g)
    elif kind in ('cornerblock', 'dcorner'):
        b = blk('block', c); info = 'gaps'
        for k in range(3): g, s = gap(), sg(); towall(b, k, s, g); info += ' %g' % (g * s)
        B = [b]; L = sc.block_loads(b)
    elif kind in ('floorsheet', 'dsheet'): b = sheet(); g = gap(); towall(b, 2, -1, g); B = [b]; L = sc.sheet_loads(b); info = 'gap %g' % g
    elif kind == 'midsheet': b = sheet(); B = [b]; L = sc.sheet_loads(b)
    elif kind == 'cornersheet':
        b = sheet(); g, g2, s = gap(), gap(), sg(); towall(b, 2, 1, g); towall(b, 0, s, g2); B = [b]; L = sc.sheet_loads(b); info = 'ceiling %g side %g' % (g, s * g2)
    elif kind in ('pair', 'pairone', 'wallpair', 'blocksheet'):
        H2 = (u(.7, 1.), u(.6, .9), u(.3, .45)); c[2] = 2.1; a = blk('low', c); b = blk('high', np.array(c) + [u(-.4, .4), u(-.3, .3), 0], H2); g = gap(.08, .3)
        if kind == 'pairone': (a if sg() > 0 else b).update(Q=np.eye(3).tolist())
        if kind == 'blocksheet': b.update(half=[1.3, 1., .05], Q=sc.about((ax[0], ax[1], 0), .12))
        if kind == 'wallpair': towall(a, 2, -1, .15)
        onto(a, b, 2, g); info = 'gap %g' % g
        if kind == 'wallpair': g2 = gap(.08, .3); s = max(0, 0); d = g2 - min(pts(a)[:, 0].min(), pts(b)[:, 0].min()); a['c'][0] += d; b['c'][0] += d; info += ' floor .15 side %g' % g2
        B = [a, b]; L = pair_loads(a, b)
        if kind == 'blocksheet': L['bend_high'] = sc.sheet_loads(b)['bend']
    elif kind == 'dpair':                          # turned about y only, middle plane kept
        c[1] = 3; c[2] = 2.1; a = sc.box('low', ratio(), c, H, sc.roty(t)); b = sc.box('high', ratio(), np.array(c) + [u(-.4, .4), 0, 0], (u(.7, 1.), u(.6, .9), u(.3, .45)), sc.roty(-u(.1, .4))); g = gap(.08, .3); onto(a, b, 2, g); B = [a, b]; L = pair_loads(a, b); info = 'gap %g' % g
    elif kind in ('ghosttilt', 'dghost'):          # second body is water by another name: answer = first body alone
        if kind[0] == 'd': c[1] = 3; ax = np.array([0, 1., 0])
        c[2] = 2.3; a = blk('block', c); b = sc.box('ghost', 1, np.array(c) + [u(-.4, .4), 0 if kind[0] == 'd' else u(-.3, .3), 0], (.8, .7, .3), sc.about((0, 1, 0) if kind[0] == 'd' else r.normal(size=3), u(.1, .5))); g = gap(.05, .3); onto(a, b, 2, g); B = [a, b]; L = sc.block_loads(a); info = 'gap %g' % g
    for b in B: b['c'] = [float(v) for v in b['c']]
    return dict(sc.fin(f'{kind}-{seed}', B, L, al), info=info)
_old = sc.get
def get(n):
    k, *a = n.split('-')
    if k in KIND: return draw(k, int(a[0]))
    if k == 'alone': S = draw(a[0], int(a[1])); S['bodies'] = S['bodies'][:1]; return dict(S, name=n)
    return _old(n)
sc.get = get
