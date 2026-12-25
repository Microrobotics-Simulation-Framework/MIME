"""Sweeps for the 2-D rules.  Use: run2.py BODY RULE D MODE [NOFF]   (MODE: path, birth)"""
import sys
import numpy as np
import w2

PHI = {'disc': 0.2, 'ellipse': 0.5, 'box': 0.3, 'fin': 0.4, 'wavy': 0.15}
RMAX = {'disc': 2.3, 'ellipse': 4.0, 'box': 1.77, 'fin': 1.7, 'wavy': 2.5}
E = 1e-30
_ref = {}


def mcount(rule, d):
    return (3 * d + 2) // 2 + 1 if rule == 'P' else d + 1


def one(name, rule, d, c, phi, panels, ref):
    m = mcount(rule, d)
    U = (np.cos(1.1), np.sin(1.1)); om = 1.0 / RMAX[name]
    g = w2.Geo(panels, c, phi, m)
    gU = w2.Geo(panels, (c[0] + 1j * E * U[0], c[1] + 1j * E * U[1]), phi, m)
    gR = w2.Geo(panels, c, phi + 1j * E * om, m)
    Ax, Ay = g.Ax.real, g.Ay.real
    clo = np.abs(Ax - Ay).max()
    fU, fR = g.flux(U, 0.0), g.flux((0, 0), om)
    rU = max(np.abs(gU.Ax.imag / E - fU).max(), np.abs(gU.Ay.imag / E - fU).max())
    rR = max(np.abs(gR.Ax.imag / E - fR).max(), np.abs(gR.Ay.imag / E - fR).max())
    r = w2.Geo(ref, c, phi, 62 if name == 'wavy' else 48)
    err = np.abs(Ax - r.Ax.real).max()
    tot = Ax.sum() - r.Ax.real.sum()
    lo = min(Ax.min(), g.Ldx.real.min(), g.Ldy.real.min())
    hi = max(Ax.max() - 1, g.Ldx.real.max() - 1, g.Ldy.real.max() - 1)
    chk = g.check_cuts().max() if len(g.cuts) else 0.0
    ncut = int(g.cut.sum()); pts = g.npts[g.cut]
    return dict(clo=clo, rU=rU, rR=rR, err=err, tot=tot, lo=lo, hi=hi, chk=chk, ncut=ncut,
                pmax=int(pts.max()), pmean=float(pts.mean()), flat=g.nflat + gU.nflat + gR.nflat)


def poses(name, mode, noff, panels):
    phi = PHI[name]
    if mode == 'path':
        t = np.linspace(0.0, 2.0, noff)
        return [((10.123 + ti * np.cos(0.37), 9.871 + ti * np.sin(0.37)), phi, 'p%03d' % k) for k, ti in enumerate(t)]
    xmax, xmin, ymax, ymin = w2.extremes(panels, phi)
    out = []
    for dl in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3):
        out.append(((13.0 + dl - xmax, 9.871), phi, 'xmax%g' % dl))
        out.append(((7.0 - dl - xmin, 9.871), phi, 'xmin%g' % dl))
        out.append(((10.123, 13.0 + dl - ymax), phi, 'ymax%g' % dl))
        out.append(((10.123, 7.0 - dl - ymin), phi, 'ymin%g' % dl))
    return out


def main():
    name, rule, d, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    noff = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    panels = w2.body(name, rule, d); ref = w2.body(name, 'T', 0)
    keys = ('clo', 'rU', 'rR', 'err', 'tot', 'lo', 'hi', 'chk')
    worst = {k: 0.0 for k in keys}; worst['lo'] = 1.0; npz = []; flat = 0; pm = 0; pmean = []
    for (c, phi, tag) in poses(name, mode, noff, panels):
        r = one(name, rule, d, c, phi, panels, ref)
        for k in keys:
            worst[k] = min(worst[k], r[k]) if k == 'lo' else max(worst[k], abs(r[k]) if k == 'tot' else r[k])
        flat += r['flat']; pm = max(pm, r['pmax']); pmean.append(r['pmean'])
        if mode == 'birth':
            print('  %-12s clo %.1e rU %.1e rR %.1e err %.1e' % (tag, r['clo'], r['rU'], r['rR'], r['err']))
    print('SUM %s %s d=%d %s n=%d | closure %.2e | rate-flux transl %.2e rot %.2e | area err piece %.2e body %.2e | least %.1e over %.1e | cut check %.2f of floor | points a piece mean %.0f max %d | flat %d'
          % (name, rule, d, mode, noff, worst['clo'], worst['rU'], worst['rR'], worst['err'], worst['tot'],
             worst['lo'], worst['hi'], worst['chk'], np.mean(pmean), pm, flat))


if __name__ == '__main__':
    main()
