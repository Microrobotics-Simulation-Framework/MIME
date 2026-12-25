"""job sets for pl.py"""
import numpy as np
CASES = ('film', 'str', 'fin', 'cor')
QS = (16., 11.3, 8., 5.66, 4., 2.83, 2., 1.41, 1.)
P3 = ((1, 0), (2, 1), (3, 2))                       # (seed, pose)


def J(case, tag, seed=1, pose=0, x=None, **pl): return dict(case=case, tag=tag, seed=seed, pose=pose, x=x, pl=pl)
def fam(q, beta=None, **k): return dict(rho=6.4 / q, gamma=2. / q, kappa=8. / q, beta=.125 * q if beta is None else beta, **k)
def tips():
    from pl import FIN
    (cx, cy), a, L, t = FIN; return [(cx + s * L * np.cos(a), cy + s * L * np.sin(a)) for s in (-1, 1)]


def tiny(): return [J('str', 'b1', q=8., **fam(8., 1.)), J('str', 'draft', q=8., bal=0, **fam(8.)), J('str', 'tie', q=4., **fam(4.)), J('str', 'draft', q=4., bal=0, **fam(4.)), dict(J('str', 'drv', **fam(16., 8.)), theta=.5, its=3), dict(case='str', seed=1, ref=1), J('cor', 'hand', rho=1.6, gamma=.5, kappa=2., beta=1., acap=.2), J('fin', 'hand', rho=.4, gamma=.5, kappa=2., beta=1., zones=[(*p, .15, 1.6) for p in tips()]), J('film', 'b1', q=8., **fam(8., 1.)), J('str', 'blind', q=4., blind=1, **fam(4., 1.))]
def draft(): return [J(c, 'draft', s, p, q=q, bal=0, **fam(q)) for q in QS[2:] for c in CASES for s, p in P3]
def b1(): return [J(c, 'b1', s, p, q=q, **fam(q, 1.)) for q in QS for c in CASES for s, p in P3]
def binf(): return [J(c, 'binf', q=q, **fam(q, 8.)) for q in QS for c in CASES]
def b1c(): return [J('cor', 'b1c', s, p, q=q, acap=.8 * (6.4 / q) ** -2.67, **fam(q, 1.)) for q in QS for s, p in P3]          # corner depth tied to the smooth cells by the corner's exponent
def hand():
    o = [J('film', 'hand', rho=r, gamma=k / 4, kappa=k, beta=b) for k in (1., 2., 4., 8., 16.) for r in (.4, .8, 1.6, 3.2) for b in (1., 8.)]
    o += [J('str', 'hand', rho=r, gamma=k / 4, kappa=k, beta=b) for r in (.4, .57, .8, 1.13, 1.6, 2.26, 3.2) for k in (1., 4.) for b in (1., 8.)]
    o += [J('fin', 'hand', rho=r, gamma=.5, kappa=2., beta=b, zones=[(*p, .15, rt) for p in tips()]) for r in (.1, .2, .4, .8, 1.6) for rt in (.4, .8, 1.6, 3.2) for b in (1., 8.) if b == 1. or r in (.2, .4)]
    o += [J('cor', 'hand', rho=r, gamma=.5, kappa=2., beta=b, acap=.8 * 2. ** -m) for m in (0, 1, 2, 3, 4, 5, 6, 8, 10) for r in (.8, 1.6, 3.2, 6.4) for b in (1., 8.) if b == 1. or r == 1.6]
    return o
def blind(): return [J('str', 'blind', s, p, q=q, blind=1, **fam(q, 1.)) for q in (4., 2., 1.) for s, p in P3]
def drv():
    st = dict(film=fam(16., 8.), str=fam(16., 8.), fin=dict(rho=.1, gamma=.5, kappa=2., beta=8.), cor=dict(rho=.8, gamma=.5, kappa=2., beta=8., acap=.8))
    o = [dict(J(c, 'drv', **st[c]), theta=t) for c in CASES for t in (.5, .25)]
    return o + [dict(J('str', 'drvblind', blind=1, **fam(16., 8.)), theta=.5)]
def refs(): return [dict(case='film', seed=1, ref=1)] + [dict(case='str', seed=s, ref=1) for s in (1, 2, 3)]
def fine(): return [J(c, 'fine', s, p, q=.5, **fam(.5, 1.)) for c in ('fin', 'cor') for s, p in P3[:2]] + [J('cor', 'fine', q=.5, acap=.8 * 2. ** -16, **fam(.5, .5)), J('fin', 'fine', q=.7, **fam(.7, .5))]
XP = np.linspace(-.3, .3, 41)          # shifts of the disc from its place over the first thin disc
def path(): return [J('str', 'path', x=float(x), q=q, **fam(q, 1.)) for x in XP for q in (4., 2., 1.)]
def pathd(): return [J('str', 'pathd', x=float(x), q=q, bal=0, **fam(q)) for x in XP for q in (4., 2.)]
def pathref(): return [dict(case='str', seed=1, x=float(x), ref=1) for x in XP]
# second launch
def b1h(): return [dict(J(c, 'b1h', s, p, q=q, **fam(q, 1.), **(dict(acap=.8 * (6.4 / q) ** -2.67) if c == 'cor' else {})), h=.5) for q in QS[2:] for c in CASES for s, p in P3]
def cv(): return [dict(J('fin', 'cv', s, p, q=q, rho=.1, gamma=.5, kappa=2., beta=1., zones=[(*t, .15, 6.4 / q) for t in tips()]), h=h) for h in (1., .5) for q in QS for s, p in P3]      # the fin's faces ask nothing, its round ends their radius / rho
def drvx(): return [dict(d, tag='drvx', its=26, wmax=20000) for d in drv() if d['theta'] == .5 and d['tag'] == 'drv']
def held(): return [dict(case='str', seed=s, ref=1) for s in range(4, 10)] + [J('str', 'held', s, s % 3, q=q, **fam(q, 1.)) for q in (4., 2.) for s in range(4, 10)]
def refs2(): return [dict(case='film', seed=1, ref=1, truncs=[t]) for t in ((24, 16), (40, 30), (60, 44), (24, 16, 3.), (40, 30, 3.), (40, 30, .6, 2.4))]
SETS = dict(b1h=b1h, cv=cv, drvx=drvx, held=held, refs2=refs2, tiny=tiny, draft=draft, b1=b1, binf=binf, b1c=b1c, hand=hand, blind=blind, drv=drv, refs=refs, fine=fine, path=path, pathd=pathd, pathref=pathref)
if __name__ == '__main__': print({k: len(v()) for k, v in SETS.items()})
