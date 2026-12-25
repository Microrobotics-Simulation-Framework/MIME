"""job lists"""
import numpy as np
A0 = (.21, .37, 0.); T5 = (.058086, .341849, .5)
J = lambda tag, kind, par, pose, do='ab', **k: dict(tag=tag, kind=kind, par=par, pose=[float(v) for v in pose], do=do, **k)
W = lambda g0, eps, m: dict(A=eps * g0, m=m, gap=g0 - eps * g0)
def cut(): return [J('cut', 'flat', dict(gap=1e-3), A0, 'as'), J('cut', 'flat', dict(gap=1e-3), T5, 'as'), J('cut', 'wave', W(1e-3, .3, 64), A0, 'as'), J('cut', 'wave', W(1e-3, .3, 64), T5, 'as'), J('cut', 'wave', W(1e-3, .3, 32), A0, 'as'), J('cut', 'wave', W(1e-3, .3, 64), A0, 'as', kw=dict(rho=12.8))]
def one(): return [J('one', 'cyl', dict(R=6., gap=.01), T5, 'ab', ref=[.5])]
def lowres():
    """how the lower side closes with its own lattice; same poses"""
    c = [('cyl', dict(R=6., gap=.1), T5), ('cyl', dict(R=6., gap=1e-3), T5), ('flat', dict(gap=1e-3), T5), ('wave', W(1e-3, .3, 64), T5)]; return [J('low', k, p, q, 'ab', optL=dict(scale=s)) for k, p, q in c for s in (1., .5, .25)]
SETS = dict(cut=cut, one=one, lowres=lowres)
LEAF = {.1: 2.**-3, .01: 2.**-5, 1e-3: 2.**-7, 1e-4: 2.**-8}
def design():
    r = np.random.default_rng(20261225); P = lambda: (r.random(), r.random(), r.random() * np.pi / 2); c = lambda g: dict(R=6., gap=g); o = []
    o += [J('plain', 'cyl', c(.1), P(), 'ab', ref=[.5]), J('plain', 'cyl', c(1e-3), P(), 'ab', ref=[.5]), J('plain', 'flat', dict(gap=3e-3), P(), 'ab', ref=[.5])]
    o += [J('wave', 'wave', W(1e-3, .3, 64), A0, 'abs'), J('wave', 'wave', W(1e-3, .3, 64), T5, 'abs'), J('wave', 'wave', W(1e-3, .3, 32), A0, 'abs'), J('wave', 'wave', W(4e-3, .25, 40), P(), 'ab', ref=[.5]), J('wave', 'wave', W(3e-4, .15, 128), P(), 'ab'), J('wave', 'wave', W(1e-2, .5, 16), P(), 'ab', ref=[.5])]
    o += [J('under', 'cyl', c(1e-3), (.21, -1e-3 * LEAF[1e-3], 0.), 'ab', ref=[1.]), J('under', 'cyl', c(1e-2), (.21, -.1 * LEAF[.01], 0.), 'ab', ref=[1.]), J('under', 'cyl', c(1e-4), (.21, -.1 * LEAF[1e-4], 0.), 'ab', ref=[1.])]
    o += [J('sliver', 'cyl', c(1e-2), (.21, 1e-6 * LEAF[.01], 0.), 'ab', ref=[.5])]
    o += [J('corner', 'rect', dict(a=3., b=2., th=.4, gap=.05), P(), 'ab', ref=[.5]), J('corner', 'rect', dict(a=3., b=2., th=0., gap=.02), P(), 'ab', ref=[.5])]
    o += [J('two', 'two', dict(R=3., gap=.02, R2=2., gap2=.005, th=.9), P(), 'ab', ref=[.5]), J('two', 'two', dict(R=2., gap=1., R2=2., gap2=1e-3, th=.2), P(), 'ab', ref=[.5])]
    o += [J('capped', 'cyl', c(1e-4), P(), 'ab', kw=dict(K_max=5), ref=[1.])]
    o += [J('free', 'cyl', dict(R=3., gap=6.), P(), 'ab', ref=[.5]), J('free', 'ell', dict(a=4., b=1.5, th=.5, gap=4.), P(), 'ab', ref=[.5])][:1 + 1]
    return o
SETS['design'] = design
def held(seed):
    """the held-out set: 170 cases drawn from one seed"""
    r = np.random.default_rng(seed); u = r.uniform; lg = lambda a, b: float(10**u(np.log10(a), np.log10(b))); P = lambda: (r.random(), r.random(), r.random() * 2 * np.pi); c = lambda g, R=6.: dict(R=R, gap=g); o = []; R2 = [.5, .25]
    for i in range(50): g0, e, m = lg(2e-4, 1e-2), u(.05, .6), int(round(lg(8, 128))); o.append(J('wave', 'wave', W(g0, e, m), P(), 'ab', ref=R2))
    for i in range(15): o.append(J('plain', 'cyl', c(lg(1e-5, .1), u(1.5, 6.)), P(), 'ab', ref=R2))
    for i in range(10): o.append(J('plain', 'flat', dict(gap=lg(1e-4, .03)), P(), 'ab', ref=R2))
    for i in range(20):                                                       # a lattice line of whole cells just under the wall, aligned box, four quarter turns
        g = lg(1e-4, .05); d = lg(1e-6, .3) * 2.**np.floor(np.log2(np.sqrt(6 * g) / 6.4)); q = int(r.integers(4)); n = np.array([[0., 1.], [1., 0.], [0., -1.], [-1., 0.]][q]); t = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]][q]); x = r.random()
        o.append(J('under', 'cyl' if i % 4 else 'flat', c(g) if i % 4 else dict(gap=g), (*(-d * n + x * t), q * np.pi / 2), 'ab', ref=R2, off=float(d), two=1))
    for i in range(15):                                                       # slivers: a line just inside the fluid at the wall or at the body, one part in 1e2 to 1e9 of a cell
        g = lg(1e-3, .1); d = 10**-u(2, 9); top = i % 2; o.append(J('sliver', 'cyl' if i % 3 else 'flat', c(g) if i % 3 else dict(gap=g), (r.random(), g - d if top else d, 0.), 'ab', ref=R2, off=float(d), top=top))
    for i in range(15): o.append(J('corner', 'rect', dict(a=u(1.5, 4.), b=u(.8, 3.), th=0. if i % 3 == 0 else u(.02, np.pi / 2), gap=lg(3e-3, .3)), P(), 'ab', kw=dict(K_max=7), refkw=dict(K_max=8), ref=[.7, .5]))
    for i in range(15): o.append(J('two', 'two', dict(R=u(1.5, 3.5), gap=lg(1e-3, 2.), R2=u(1., 3.), gap2=lg(1e-4, .3), th=u(.35, np.pi - .35)), P(), 'ab', ref=R2))
    for i in range(12): g = lg(1e-5, 1e-3); o.append(J('capped', 'cyl' if i % 3 else 'flat', c(g) if i % 3 else dict(gap=g), P(), 'ab', kw=dict(K_max=int(r.integers(3, 7)) if i % 3 else int(r.integers(1, 3))), ref=[.5, .25]))
    for i in range(18): o.append(J('free', 'cyl', c(u(2., 8.), u(1.5, 4.)), P(), 'ab', ref=R2) if i % 3 == 0 else J('free', 'ell', dict(a=u(2., 4.), b=u(.8, 2.), th=u(0, np.pi), gap=u(2., 6.)), P(), 'ab', ref=R2) if i % 3 == 1 else J('free', 'rect', dict(a=u(1.5, 3.), b=u(.8, 2.), th=u(0, np.pi / 2), gap=u(2., 6.)), P(), 'ab', kw=dict(K_max=7), refkw=dict(K_max=8), ref=[.7, .5]))
    for i, j in enumerate(o): j['n'] = i; j['case'] = i
    return o
def design2():
    """the design set again with the final numbers and two reference levels"""
    o = design()
    for j in o:
        j['ref'] = [.7, .5] if j['kind'] == 'rect' else [.5, .25]
        if j['kind'] == 'rect': j['kw'] = dict(K_max=9); j['refkw'] = dict(K_max=10)
        if j['tag'] == 'under': j['two'] = 1
    return o
SETS['design2'] = design2
def dev():
    """bounds and answers only, no reference: does anything stop (another seed of the same generator)"""
    o = [j for j in held(1) if j['tag'] in ('corner', 'two', 'free', 'capped', 'sliver', 'under')]
    for j in o: j.pop('ref')
    return o
SETS['dev'] = dev
def big():
    """the largest corner case of the development seed, with its references: memory check"""
    return [max((j for j in held(1) if j['tag'] == 'corner'), key=lambda j: j['par']['a'] + j['par']['b'])]
SETS['big'] = big
def heldout():
    from seed import SEED
    return held(SEED)
SETS['held'] = heldout
def heldell():
    """the held-out ellipses again (about 800 arcs each), the references by the faster sums"""
    return [dict(j, fast=1) for j in heldout() if j['kind'] == 'ell']
def fastck():
    """the two ways of the references against each other"""
    j = [q for q in dev() if q['kind'] == 'ell'][:1] + [q for q in design2() if q['tag'] == 'wave'][2:3]; return [dict(q, do='a', ref=[.5], fast=f) for q in j for f in (0, 1)]
SETS['heldell'] = heldell; SETS['fastck'] = fastck
def deep():
    """references of the held-out bodies with corners at deeper limits (the first ones shared one depth limit)"""
    o = []
    for j in heldout():
        if j['kind'] == 'rect': j.pop('ref'); o.append(dict(j, do='', deep=[10, 12]))
    return o
SETS['deep'] = deep
def rest():
    """held-out cases waiting behind slow ones in the same arm: the same cases, one an arm"""
    H = heldout(); return [H[i] for i in (61, 67, 69, 74, 96, 98, 99, 102, 105, 111, 118, 124, 126, 131, 155)]
SETS['rest'] = rest
def last():
    """the held-out cases still running after two hours (the deepest waves): references by the faster sums, as in heldell"""
    H = heldout(); return [dict(H[i], fast=1) for i in (4, 10, 12, 17, 39, 42, 45, 48, 54)]
SETS['last'] = last
