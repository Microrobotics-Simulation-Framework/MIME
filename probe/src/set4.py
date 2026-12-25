"""100 fresh cases from one seed: 25 films, 20 wobbling films, 15 rims, 25 thin bodies, 15 ordinary poses; case 100: concentric discs, exact values known.
kind 'mix': list b of ('d', x, y, r) disc, ('r', x, y, a, b, angle) rectangle, ('s', x, y, a, t, angle) flat body with round ends, ('p', x, y, l, w, angle) needle (triangle, l long, w wide at its foot)"""
import numpy as np, cases25 as C, fresh, sets3
OLD = fresh.shape
def body(q):
    if q[0] == 'd': return C.disc((q[1], q[2]), q[3])
    if q[0] == 'r': return C.rectangle(q[3], q[4], (q[1], q[2]), q[5])
    if q[0] == 's': return C.stadium(q[3], q[4], (q[1], q[2]), q[5])
    l, w = q[3], q[4]; return C.polygon([(-l / 3, -w / 2), (2 * l / 3, 0.), (-l / 3, w / 2)], (q[1], q[2]), q[5])
def shape(j, move=0.):
    if j['kind'] != 'mix': return OLD(j, move)
    return [body(q) for q in j['par']['b']], C.Curve(C.box(-18, 18, 0, 24)['curves'][0].segs)
fresh.shape = shape; case = fresh.case
def draw(seed):
    r = np.random.default_rng([seed, 4]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(10**r.uniform(np.log10(a), np.log10(b))); ang = lambda: u(0, 2 * np.pi); o = []; P = lambda: [r.random(), r.random(), ang()]; dy = lambda x: float(np.round(x * 8) / 8)
    J = lambda tag, sub, kind, par, pose=None, kw=None, **k: o.append(dict(tag=tag, sub=sub, kind=kind, par=par, pose=[float(v) for v in (pose or P())], kw=kw or {}, pad=1 if kind == 'cavity' else 0, **k))
    # films
    for i in range(8): J('film', 'disc', 'cyl', dict(R=u(1.5, 6.), gap=lg(1e-4, .1)))
    for i in range(6): a, b = u(1., 3.), u(1., 3.); g, t = lg(3e-4, .1), u(0, np.pi); y = u(8., 11.); J('film', 'two discs', 'multi', dict(d=[(0., y, a), (float((a + b + g) * np.cos(t)), float(y + (a + b + g) * np.sin(t)), b)]))
    for i in range(4): c = lg(.03, 1.); J('film', 'cavity', 'cavity', dict(Ro=u(5., 10.), c=c, gap=c * max(lg(.05, 1.), 5e-4 / c)))
    for i in range(4): a, b, a2, b2 = u(1., 2.5), u(.5, 1.5), u(.6, 2.), u(.5, 1.5); J('film', 'faces', 'faces', dict(a=a, b=b, a2=a2, b2=b2, x=u(-1.5, 1.5), gap=lg(8e-3, .1)), kw=dict(K_max=7))
    for i in range(3): t = u(.4, 1.2); J('film', 'round ends', 'mix', dict(b=[('s', 0., t + lg(8e-3, .08), u(.6, 2.), t, 0.)]))
    # wobbling films
    for i in range(8): R, g = u(1.5, 5.), lg(1.5e-3, 3e-2); J('wobble', 'gear', 'gear', dict(R=R, gap=g, A=g * lg(.15, 1.5), N=int(r.integers(14, 56)), ph=-np.pi / 2 + u(0, .3)))
    for i in range(12):
        flat = i % 3 == 0; g = lg(6e-3, 3e-2) if flat else lg(8e-4, 1e-2); q = dict(gap=g, A=.5 * g * lg(.15, 1.5), m=int(r.integers(5, 30)), wx=u(-.4, .4), x=0.)
        if flat: a = u(.5, 1.5); q.update(a=a, b=u(.5, 1.5), wa=a * u(1.1, 1.5))
        else: R = u(1.5, 5.); q.update(R=R, wa=float(np.sqrt(2 * R * g) * u(3., 7.)))
        J('wobble', 'flat over waves' if flat else 'disc over waves', 'wwall', q, kw=dict(K_max=8) if flat else {})
    # rims under a depth limit
    for i in range(15):
        k = i % 3; a = u(.5, 3.); b = u(.4, 1.5) if k != 1 else u(.02, .2); th = lg(2e-3, .1) * (-1)**i if k == 2 else 0.; g = lg(3e-3, .1); low = a * abs(np.sin(th)) + b * np.cos(th)
        J('rim', ('box', 'plate', 'tilted')[k], 'mix', dict(b=[('r', 0., float(g + low), a, b, th)], gap=g), pose=[r.random(), r.random(), 0. if r.random() < .4 else ang()], kw=dict(K_max=int(r.integers(2, 8))))
    # thin bodies: 0.3 to 0.01 of a cell thick, lattice line through a centre (on), 1e-3 to 1e-9 of a cell beside it (near), anywhere, turned (off)
    W = ['thread'] * 3 + ['plate'] * 3 + ['needle'] * 3 + ['round plate'] * 3 + ['close threads'] * 3 + ['thread, plate'] * 3 + ['thread at wall'] * 3 + ['three threads'] * 2 + ['thread, disc'] * 2
    for i, w in enumerate(W):
        pos = ('on', 'near', 'off')[i % 3]; free = r.random() < .33; K = int(r.integers(1, 5)); cell = .5 if free else .5**K; t = lg(.01, .3) * cell / 2; sharp = w in ('plate', 'needle', 'thread, plate')
        if free: K = 6 if sharp else 12
        H = .5**(3 if free else K); x, y, a = dy(u(-3., 3.)), dy(u(3.5, 10.)), u(.5, 2.); th = (0., np.pi / 2)[int(r.integers(2))] if r.random() < .4 else u(0, np.pi)
        if w == 'thread': b = [('d', x, y, t)]
        if w == 'plate': b = [('r', x, y, a, t, th)]
        if w == 'needle': b = [('p', x, y, a, 4 * t, th)]
        if w == 'round plate': b = [('s', x, y, a, t, th)]
        if w == 'close threads': d, e = t * lg(.3, 10.), ang(); q = t * u(.5, 1.); b = [('d', x, y, t), ('d', float(x + (t + q + d) * np.cos(e)), float(y + (t + q + d) * np.sin(e)), q)]
        if w == 'thread, plate': d = dy(u(.25, .75)) + t; b = [('r', x, y, a, t, th), ('d', float(x - d * np.sin(th)), float(y + d * np.cos(th)), t * u(.5, 1.))]
        if w == 'thread at wall': b = [('d', x, t * (1 + lg(.3, 10.)), t)]
        if w == 'three threads': b = [('d', x, y, t), ('d', x + dy(u(.25, 1.)), y, t * u(.5, 1.)), ('d', x, y + dy(u(.25, 1.)), t * u(.5, 1.))]
        if w == 'thread, disc': R = u(1., 2.5); e = u(-.4, .4) * np.pi; d = R + t + lg(.02, .6); b = [('d', float(x + d * np.cos(e)), float(y + d * np.sin(e)), R), ('d', x, y, t)]
        k = int(r.integers(len(b))) if w != 'thread, disc' else 1; c = b[k][1:3]
        if pos == 'off': pose = P()
        else: e = 0. if pos == 'on' else (-1)**i * 10**-u(3, 9); pose = [(c[0] / H) % 1. * H + (e if r.random() < .5 else u(.2, .8)) * H, (c[1] / H) % 1. * H + e * H, 0.]
        J('thin', w, 'mix', dict(b=b, t=t), pose, dict(K_max=K), pos=pos, free=int(free), cell=cell, line=k)
    # ordinary poses
    for i in range(15):
        k = i % 5; y = u(4., 14.); x = u(-6., 6.)
        if k == 0: b = [('d', x, y, u(.7, 3.))]
        if k == 1: b = [('r', x, y, u(.7, 2.2), u(.5, 1.5), ang())]
        if k == 2: R = u(.6, 2.); b = [('d', x, y, R), ('d', float(x + R + 1.3 + u(.3, 3.)), y + u(-.5, 2.), 1.3)]
        if k == 3: b = [('p', x, y, u(2., 4.), u(1.5, 3.), ang())]
        if k == 4: R = u(.6, 1.8); b = [('d', x, y, R), ('s', float(x - R - 2.4 - u(.3, 2.)), y, u(.5, 1.5), u(.4, .8), ang())]
        J('ordinary', ('disc', 'box', 'two discs', 'triangle', 'disc, round plate')[k], 'mix', dict(b=b), kw=dict(K_max=7) if k in (1, 3) else {})
    J('exact', 'concentric', 'cavity', dict(Ro=6., c=.2, gap=.2)); J = None
    for i, j in enumerate(o): j['case'] = i
    return o
if __name__ == '__main__':
    import sys, collections
    H = draw(int(sys.argv[1], 0)); print(len(H), collections.Counter(j['tag'] for j in H))
    for j in H: print(j['case'], j['tag'], j['sub'], j['par'], np.round(j['pose'], 5).tolist(), j['kw'], j.get('pos'))
