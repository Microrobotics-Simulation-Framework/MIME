"""closure of 2-D cut pieces by several rules. usage: run2.py family seed count out.json"""
import sys, json
import numpy as np
from c2 import Ell, closure

RULES = {
    'A4': dict(kind='true', n=4, flat=0),              # the present kind: plain Gauss, wall read at the line ends
    'A8': dict(kind='true', n=8, flat=0),
    'B4': dict(kind='true', n=4, flat=2),              # ends flattened (x like s^2)
    'B8': dict(kind='true', n=8, flat=2),
    'B16': dict(kind='true', n=16, flat=2),
    'B8q': dict(kind='true', n=8, flat=4),             # ends flattened more (x like s^4)
    'D4': dict(kind='body', n=4, d=4, ns=8, flat=2),   # one body: polynomials through d + 1 wall points a panel
    'D8': dict(kind='body', n=4, d=8, ns=16, flat=2),
    'D12': dict(kind='body', n=4, d=12, ns=24, flat=2),
    'D8s': dict(kind='body', n=4, d=8, ns=9, flat=2),  # the same body with too few lines for degrees 2 and 3
    'D8p': dict(kind='body', n=4, d=8, ns=16, flat=0), # the body in plain x
    'R4': dict(kind='root', n=4, d=4, ns=16, flat=4),  # one body, height = square of a polynomial: never negative
    'R8': dict(kind='root', n=4, d=8, ns=32, flat=4),
    'R12': dict(kind='root', n=4, d=12, ns=48, flat=4),
    'R8s': dict(kind='root', n=4, d=8, ns=16, flat=4), # the same body with lines enough for degree 1 only
    'R8f': dict(kind='root', n=4, d=8, ns=32, flat=2), # the root rule with the weaker flattening
    'D8q': dict(kind='body', n=4, d=8, ns=16, flat=4),
    'R16': dict(kind='root', n=4, d=16, ns=64, flat=4),
    'C8': dict(kind='rootc', n=4, d=8, ns=32, flat=2), # root rule, weaker flattening, the closing end of one wall taken out as a factor
    'C12': dict(kind='rootc', n=4, d=12, ns=48, flat=2),
    'N8': dict(kind='node', n=4, d=8, ns=16, flat=2),  # one body, the lines stand on the d + 1 wall points themselves
    'N12': dict(kind='node', n=4, d=12, ns=24, flat=2),
    'N16': dict(kind='node', n=4, d=16, ns=32, flat=2),
    'F4': dict(kind='fact', n=4, d=4, ns=12, flat=2),  # the zero ends of the height as a factor, the rest a plain polynomial
    'F8': dict(kind='fact', n=4, d=8, ns=20, flat=2),
    'F12': dict(kind='fact', n=4, d=12, ns=28, flat=2),
}
REF = dict(kind='true', n=40, flat=2)


def scene(fam, rng):
    u = lambda a, b: rng.uniform(a, b)
    if fam == 'body':                                  # one body through the cell
        a, b = np.exp(u(np.log(0.3), np.log(4))), np.exp(u(np.log(0.3), np.log(4)))
        return [Ell([u(-1, 2), u(-1, 2)], a, b, u(0, np.pi))], None
    if fam == 'small':                                 # a body smaller than the cell
        return [Ell([u(0.1, 0.9), u(0.1, 0.9)], u(0.05, 0.45), u(0.05, 0.45), u(0, np.pi))], None
    if fam == 'film':                                  # a body near the cavity wall, both in the cell
        R, th = u(2, 6), u(0, 2 * np.pi)
        e = np.array([np.cos(th), np.sin(th)])
        c = np.array([u(0.2, 0.8), u(0.2, 0.8)]) - R * e
        gap, r = 10**u(-4, -0.5), u(0.4, 1.5)
        return [Ell(c + (R - gap - r) * e, r, r)], Ell(c, R, R)
    if fam in ('tipc', 'tipb', 'tipfar'):              # a tiny piece at a vertex: cavity wall, body wall, and the far vertex
        k = rng.integers(1, 13)
        dl = 10.0**(-k) * u(1, 9.99)
        al = u(0.15, 1.42)
        e = np.array([np.cos(al), np.sin(al)])
        R = u(2, 6)
        if fam == 'tipc':
            return [], Ell(-(R - dl) * e, R, R), dl
        if fam == 'tipb':
            return [Ell((R + dl) * e, R, R)], None, dl
        return [], Ell(np.array([1.0, 1.0]) + (R - dl) * e, R, R), dl
    raise ValueError(fam)


def main(fam, seed, count, out):
    rng = np.random.default_rng(seed)
    rec = []
    for it in range(count):
        sc = scene(fam, rng)
        bodies, cav = sc[0], sc[1]
        try:
            ref = closure(bodies, cav, **REF)
        except Exception as ex:                        # a scene the panel finder cannot read is counted, not hidden
            rec.append(dict(it=it, err=str(ex)[:80]))
            continue
        row = dict(it=it, dl=(sc[2] if len(sc) > 2 else None), ref=[(b['L'], b['per'], b['vol'], b['cl'][:2]) for b in ref], r={})
        for name, kw in RULES.items():
            q = closure(bodies, cav, **kw)
            prng = np.random.default_rng(seed * 100003 + it)
            pl = closure(bodies, cav, plant=1e-6, rng=prng, **kw)
            row['r'][name] = [(b['cl'], b['wmin'], b['vol'], b['npts'], p['cl'] if p['planted'] else None) for b, p in zip(q, pl)]
        rec.append(row)
    json.dump(dict(fam=fam, seed=seed, rec=rec), open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
