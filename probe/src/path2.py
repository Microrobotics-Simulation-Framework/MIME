"""jumps of a cut cell's numbers along paths of a moving body. usage: path2.py family seed paths out.json
A path: 200 poses of a body moving on a line through the cell. Wherever the list of panels changes between two poses the
change is bracketed by halving (to about 1e-14 of the path); the cell's numbers are taken 1e-9 of the path to each side, and
the jump is that of (rule - reference rule of 40 points), since the true numbers themselves move like a root at a birth."""
import sys, json
import numpy as np
from c2 import Ell, panels, rule_panel

RULES = {
    'REF': dict(kind='true', n=40, flat=2),
    'A4': dict(kind='true', n=4, flat=0), 'B8': dict(kind='true', n=8, flat=2), 'B16': dict(kind='true', n=16, flat=2),
    'D8': dict(kind='body', n=4, d=8, ns=16, flat=2), 'D16': dict(kind='body', n=4, d=16, ns=32, flat=2),
    'N8': dict(kind='node', n=4, d=8, ns=16, flat=2), 'N16': dict(kind='node', n=4, d=16, ns=32, flat=2),
    'C8': dict(kind='rootc', n=4, d=8, ns=24, flat=2),
}


def numbers(bodies, cav, kw, feet):
    """volume, first moments about the cell's corner, the walls' vector sum and length, the wet length of the cell's sides."""
    pan, ells = panels(bodies, cav, feet)
    out = np.zeros(6)
    for p in pan:
        P, W, BP, BN, he, o = rule_panel(ells, p, **kw)
        out[0] += W.sum()
        out[1:3] += ((P + o) * W[:, None]).sum(0)
        for c in (0, 1):
            if p[('lo', 'hi')[c]][0] == 'e':
                out[3:5] += BN[c].sum(0)
            else:
                out[5] += np.abs(BN[c]).sum()
    return out


def clear(bodies, cav):
    """True if no two walls cross (the panel code does not treat crossing walls)."""
    t = np.linspace(0, 2 * np.pi, 721)
    cs = np.stack([np.cos(t), np.sin(t)], 1)
    pts = [e.c + cs @ np.linalg.cholesky(e.Qi).T for e in bodies]
    for i, e in enumerate(bodies):
        for j, p in enumerate(pts):
            if i != j and any(e.inside(q) for q in p):
                return False
    return cav is None or all(cav.inside(q) for p in pts for q in p)


def sig(bodies, cav, feet):
    pan, _ = panels(bodies, cav, feet)
    return tuple((p['lo'], p['hi']) for p in pan)


def main(fam, seed, npath, out):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    rec, skipped = [], 0
    for ip in range(npath):
        a, b, phi = np.exp(u(np.log(0.25), np.log(2))), np.exp(u(np.log(0.25), np.log(2))), u(0, np.pi)
        p0, th = np.array([u(0.1, 0.9), u(0.1, 0.9)]), u(0, 2 * np.pi)
        dr = np.array([np.cos(th), np.sin(th)])
        span = 1.5 + max(a, b)
        fixed, cav = [], None
        if fam == 'two':                                           # a second, fixed body in the cell and a cavity wall through it
            fixed = [Ell([u(0.2, 0.8), u(0.2, 0.8)], u(0.08, 0.2), u(0.08, 0.2), u(0, np.pi))]
            R, t2 = u(2, 6), u(0, 2 * np.pi)
            e = np.array([np.cos(t2), np.sin(t2)])
            cav = Ell(np.array([u(0.3, 0.7), u(0.3, 0.7)]) - (R - 0.45) * e, R, R)
        mk = lambda t: ([Ell(p0 + (t - 0.5) * 2 * span * dr, a, b, phi)] + fixed, cav)
        ts = np.linspace(0, 1, 200)
        for feet in (False, True):
            S = [sig(*mk(t), feet) for t in ts]
            for i in range(199):
                if S[i] == S[i + 1]:
                    continue
                lo, hi, s0 = ts[i], ts[i + 1], S[i]
                for _ in range(40):
                    m = 0.5 * (lo + hi)
                    if sig(*mk(m), feet) == s0:
                        lo = m
                    else:
                        hi = m
                # step 1e-9 of the path to each side: at 1e-14 the widths of the new panels are rounding of the coordinates
                s1 = sig(*mk(hi), feet)
                l0, h0 = lo, hi
                row = dict(path=ip, feet=feet, t=float(lo), n0=len(s0), n1=len(s1), j={}, j7={})
                for key, st in (('j', 1e-9), ('j7', 1e-7)):
                    lo, hi = l0 - st, h0 + st
                    if not (clear(*mk(lo)) and clear(*mk(hi))) or sig(*mk(lo), feet) != s0 or sig(*mk(hi), feet) != s1:
                        row = None
                        break
                    ref = None
                    for name, kw in RULES.items():
                        try:
                            d = numbers(*mk(hi), kw, feet) - numbers(*mk(lo), kw, feet)
                            if name == 'REF':
                                ref = d
                            d = d - ref
                            row[key][name] = [float(abs(d[0])), float(np.abs(d[1:3]).max()), float(np.abs(d[3:]).max())]
                        except Exception as ex:
                            row[key][name] = None
                if row is None:
                    skipped += 1
                    continue
                rec.append(row)
    json.dump(dict(fam=fam, seed=seed, skipped=skipped, rec=rec), open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
