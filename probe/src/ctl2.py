"""Controls for the 2-D rule P.  Use: ctl2.py plant|fd|round"""
import sys
import numpy as np
import w2
from run2 import PHI, RMAX, E, mcount


def rate_miss(panels, c, phi, m, name, plant=None):
    U = (np.cos(1.1), np.sin(1.1))
    g = w2.Geo(panels, c, phi, m, plant=plant)
    gU = w2.Geo(panels, (c[0] + 1j * E * U[0], c[1] + 1j * E * U[1]), phi, m, plant=plant)
    f = g.flux(U, 0.0)
    return g, max(np.abs(gU.Ax.imag / E - f).max(), np.abs(gU.Ay.imag / E - f).max())


def plant():
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    for name in ('disc', 'ellipse', 'box', 'fin'):
        d = 8; m = mcount('P', d); panels = w2.body(name, 'P', d)
        for dl in (1e-6, 1e-7, 1e-9, 1e-12):
            n = 0; seen_chk = 0; seen_clo = 0; seen_rate = 0; clean = 0; nclean = 0; harm_unseen = 0.0
            for _ in range(250):
                c = (10 + rng.random(), 10 + rng.random()); phi = PHI[name] + rng.random()
                g0, r0 = rate_miss(panels, c, phi, m, name)
                k = int(rng.integers(len(g0.cuts)))
                g1, r1 = rate_miss(panels, c, phi, m, name, plant=(k, dl * rng.choice([-1, 1])))
                ch0 = g0.check_cuts(); ch1 = g1.check_cuts()
                clean += int((ch0 > 1).sum()); nclean += len(ch0)
                n += 1
                s1 = ch1[k] > 1
                seen_chk += int(s1)
                clo = np.abs(g1.Ax.real - g1.Ay.real).max()
                seen_clo += int(clo > 1e-13); seen_rate += int(r1 > 1e-10)
                if not s1:
                    harm_unseen = max(harm_unseen, np.abs(g1.Ax.real - g0.Ax.real).max(), np.abs(g1.Ay.real - g0.Ay.real).max())
            print('PLANT %s move %.0e: cut check sees %d of %d | closure over 1e-13: %d | rate miss over 1e-10: %d | clean cuts flagged %d of %d | largest area change when unseen %.1e'
                  % (name, dl, seen_chk, n, seen_clo, seen_rate, clean, nclean, harm_unseen))


def fd():
    for name in ('disc', 'ellipse', 'box', 'fin'):
        d = 8; m = mcount('P', d); panels = w2.body(name, 'P', d); U = (np.cos(1.1), np.sin(1.1)); h = 1e-5
        worst = 0.0
        for t in np.linspace(0.03, 1.9, 20):
            c = (10.123 + t * np.cos(0.37), 9.871 + t * np.sin(0.37)); phi = PHI[name]
            gU = w2.Geo(panels, (c[0] + 1j * E * U[0], c[1] + 1j * E * U[1]), phi, m)
            A = lambda q: w2.Geo(panels, (c[0] + q * U[0], c[1] + q * U[1]), phi, m).Ax.real
            fdv = (8 * (A(h) - A(-h)) - (A(2 * h) - A(-2 * h))) / (12 * h)
            worst = max(worst, np.abs(fdv - gU.Ax.imag / E).max())
        print('FD %s: complex step against a 4th-order difference (step 1e-5), worst over 20 offsets %.1e' % (name, worst))


def rounding():
    cases = [('box side on a line, corners on vertices', 'boxr', (10.5, 9.75), 0.0),
             ('disc tangent to a line at a panel joint', 'disc', (13.0 - 2.3, 9.871), 0.0),
             ('disc joints on the line y = 10', 'disc', (10.123, 10.0), 0.0),
             ('disc wall through a lattice vertex', 'disc', (10 - 2.3 * np.cos(0.7), 10 - 2.3 * np.sin(0.7)), 0.2),
             ('fin tip on a lattice vertex', 'fin', (10.0 - 1.7, 10.0), 0.0),
             ('ellipse tangent to two lines', 'ellipse', None, 0.5)]
    for (txt, name, c, phi) in cases:
        d = 8; m = mcount('P', d)
        if name == 'boxr':
            v = [(-1.5, -0.75), (1.5, -0.75), (1.5, 0.75), (-1.5, 0.75)]
            panels = [w2.seg(v[k], v[(k + 1) % 4]) for k in range(4)]
        else:
            panels = w2.body(name, 'P', d)
        if c is None:
            xmax, xmin, ymax, ymin = w2.extremes(panels, phi); c = (14.0 - xmax, 11.0 - ymax)
        base = None; dA = 0.0; clo = 0.0; rm = 0.0; dL = 0.0; nflip = 0; nvar = 0; lo = 0.0
        for ex in (0.0, 2e-15, -2e-15, 1e-13, -1e-13):
            for ey in (0.0, 2e-15, -2e-15, 1e-13, -1e-13):
                cc = (c[0] + ex, c[1] + ey)
                g, r = rate_miss(panels, cc, phi, m, name)
                Ax, Ay = g.Ax.real, g.Ay.real
                clo = max(clo, np.abs(Ax - Ay).max()); rm = max(rm, r)
                lo = min(lo, Ax.min(), Ay.min(), g.Ldx.real.min(), g.Ldy.real.min(), (1 - Ax).min())
                if base is None:
                    base = (Ax, g.Ldx.real, g.Ldy.real, g.cut.copy())
                dA = max(dA, np.abs(Ax - base[0]).max())
                ch = max(np.abs(g.Ldx.real - base[1]).max(), np.abs(g.Ldy.real - base[2]).max())
                dL = max(dL, ch); nflip += int(ch > 1e-9); nvar += 1
        print('ROUND %s: 25 poses within 1e-13 | largest change of a cell area %.1e | closure %.1e | rate miss %.1e | least number %.1e | largest change of a dry face length %.1e (poses with a face changed: %d of %d)'
              % (txt, dA, clo, rm, lo, dL, nflip, nvar))


if __name__ == '__main__':
    {'plant': plant, 'fd': fd, 'round': rounding}[sys.argv[1]]()
