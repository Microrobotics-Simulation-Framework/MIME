"""cases: 30 thin bodies, 20 flat faces near the wall, 30 ordinary films, from one seed.  kind 'bodies': list of ('d', x, y, r) and ('r', x, y, a, b, angle)"""
import numpy as np, cases25 as C, fresh
SHAPE = fresh.shape
def shape(j, move=0.):
    if j['kind'] != 'bodies': return SHAPE(j, move)
    W = C.Curve(C.box(-18, 18, 0, 24)['curves'][0].segs); return [C.disc((q[1], q[2]), q[3]) if q[0] == 'd' else C.rectangle(q[3], q[4], (q[1], q[2]), q[5]) for q in j['par']['b']], W
fresh.shape = shape; case = fresh.case
def draw(seed):
    r = np.random.default_rng(seed); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(10**r.uniform(np.log10(a), np.log10(b))); o = []; dy = lambda x: float(np.round(x * 8) / 8)
    J = lambda tag, par, pose, **k: o.append(dict(tag=tag, kind='bodies', par=par, pose=[float(v) for v in pose], pad=0, **k))
    for i in range(30):
        w = i % 5; free = (i // 5) % 3 == 0; pos = ('on', 'near', 'off')[i // 10]; K = int(r.integers(1, 5)); t = lg(.01, .3) * (.5 if free else .5**K) / 2                     # t: radius or half thickness; free: of half a lattice cell, no low depth limit
        if free: K = 7 if w in (1, 3) else 12
        H = .5**(3 if free else K); y = dy(u(3.5, 10.)); x = dy(u(-3., 3.)); a = u(.5, 2.); th = 0. if r.random() < .3 else np.pi / 2 if r.random() < .3 else u(0, np.pi)
        if w == 0: b = [('d', x, y, t)]
        if w == 1: b = [('r', x, y, a, t, th)]
        if w == 2: R = u(1., 2.5); b = [('d', x + R + t + lg(.02, .6), y, R), ('d', x, y, t)]
        if w == 3: d = dy(u(.5, 1.)); b = [('r', x, y, a, t, th), ('r', x - d * float(np.sin(th)), y + d * float(np.cos(th)), dy(u(.5, 2.)), t, th)]
        if w == 4: b = [('d', x, y, t), ('d', x + dy(u(.25, 1.5)), y + dy(u(0., 1.)), t * u(.5, 1.))]
        k = -1; c = b[k][1:3]
        if pos == 'off': pose = (r.random(), r.random(), u(0, 2 * np.pi))
        else:
            e = 0. if pos == 'on' else (-1)**i * 10**-u(3, 9); pose = ((c[0] / H) % 1. * H + (e if i % 2 else .3) * H, (c[1] / H) % 1. * H + e * H, 0.)
        J('thin', dict(b=b, t=t), pose, kw=dict(K_max=K), pos=pos, free=int(free), cell=.5 if free else .5**K)
    for i in range(20):
        a, bb = u(.5, 3.), u(.02, .2) if i % 2 else u(.4, 1.5); g = lg(3e-3, .1); K = int(r.integers(2, 8)); J('rim', dict(b=[('r', 0., g + bb, a, bb, 0.)], gap=g), (r.random(), r.random(), 0. if i % 4 < 2 else u(0, 2 * np.pi)), kw=dict(K_max=K))
    F = fresh.draw(seed + 1); n = dict()
    for j in F:
        q = 'cyl' if j['tag'] in ('coarse', 'line under') and j['kind'] == 'cyl' else j['tag']; n[q] = n.get(q, 0) + 1
        if n[q] <= dict(gear=5, cavity=4, several=4).get(q, 0) or (q == 'wavy wall' and n[q] <= 5): o.append(dict(j, was=j['tag'], tag='film'))
        if q == 'corner' and n[q] in (2, 3, 4, 6): o.append(dict(j, was='corner', tag='film', kw=dict(K_max=7)))
    for i in range(8): o.append(dict(tag='film', was='cyl', kind='cyl', par=dict(R=u(1.5, 6.), gap=lg(1e-4, .1)), pose=[r.random(), r.random(), u(0, 6.28)], kw={}, pad=0))
    for i, j in enumerate(o): j['case'] = i
    return o
if __name__ == '__main__':
    for s in (1, 2): H = draw(s); print(len(H)); [print(j['case'], j['tag'], j['kind'], j['par'], j['pose'], j['kw'], j.get('pos')) for j in H[:30:1]] if s == 1 else 0
