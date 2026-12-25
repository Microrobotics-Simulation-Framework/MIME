"""Sweeps for the 3-D rule.  Use: run3.py BODY LEVEL MODE [NOFF]   (MODE: path, plant, round)"""
import sys
import numpy as np
import w3

E = 1e-30
Q0 = w3.rot((1.0, 2.0, 0.5), 0.7)
U = np.array([0.5, 0.7, -0.6]); U = U / np.linalg.norm(U)
OMD = np.array([0.3, -0.5, 0.8]); OMD = OMD / np.linalg.norm(OMD)


def make(name, level):
    if name == 'sphere':
        v, f = w3.icosphere(level, 2.5); return v, f, 4 / 3 * np.pi * 2.5 ** 3, 2.5, np.eye(3)
    if name == 'box':
        v, f = w3.box(1.55, 0.85, 1.15); return v, f, 8 * 1.55 * 0.85 * 1.15, 2.1, Q0
    if name == 'boxr':                      # sides on lattice planes when the centre is at (7.5, 7, 6.75)
        v, f = w3.box(1.5, 1.0, 0.75); return v, f, 8 * 1.5 * 1.0 * 0.75, 2.0, np.eye(3)
    v, f, vol = w3.finned_rod(); return v, f, vol, 2.6, Q0


def one(v, f, c, Q, L, crack=None):
    om = OMD / L
    g = w3.Geo3(v, f, c, Q, crack=crack)
    gU = w3.Geo3(v, f, c, Q, dU=U, crack=crack)
    gR = w3.Geo3(v, f, c, Q, dom=om, crack=crack)
    fU, fR = g.flux(U, 0 * U), g.flux(0 * U, om)
    rU = max(np.abs(a.imag / E - fU).max() for a in gU.V)
    rR = max(np.abs(a.imag / E - fR).max() for a in gR.V)
    return g, rU, rR


def path(name, level, noff):
    v, f, vol, L, Q = make(name, level)
    mv = w3.mesh_volume(v, f)
    w = dict(clo=0.0, rU=0.0, rR=0.0, tot=0.0, lo=0.0, hi=0.0); npol = []; nver = []; ncut = []
    for t in np.linspace(0.0, 2.0, noff):
        c = np.array([7.123, 6.871, 7.25]) + t * np.array([0.7, 0.5, 0.3])
        g, rU, rR = one(v, f, c, Q, L)
        V = g.V[0].real
        w['clo'] = max(w['clo'], g.closure()); w['rU'] = max(w['rU'], rU); w['rR'] = max(w['rR'], rR)
        w['tot'] = max(w['tot'], abs(V.sum() - mv))
        w['lo'] = min(w['lo'], V.min(), min(d.real.min() for d in g.dry))
        w['hi'] = max(w['hi'], V.max() - 1, max(d.real.max() for d in g.dry) - 1)
        npol.append(g.npoly[g.cut].mean()); nver.append(g.nvert[g.cut].mean()); ncut.append(g.cut.sum())
    print('SUM3 %s level %d triangles %d n=%d | closure (volume by x, y, z) %.2e | rate-flux transl %.2e rot %.2e | sum of cells against the surface\'s own volume %.2e | surface volume against the true body %.3e (relative) | least %.1e over %.1e | cut cells %.0f | polygons a cut cell %.1f | points a cut cell %.1f'
          % (name, level, len(f), noff, w['clo'], w['rU'], w['rR'], w['tot'], (mv - vol) / vol, w['lo'], w['hi'],
             np.mean(ncut), np.mean(npol), np.mean(nver)))


def plant(name, level, n):
    v, f, vol, L, Q = make(name, level)
    rng = np.random.default_rng(3)
    for dl in (1e-6, 1e-9):
        s_ax = 0; s_rate = 0; s_tot = 0; worst_small = 1.0
        for _ in range(n):
            c = np.array([7.0, 7.0, 7.0]) + rng.random(3)
            d = rng.normal(size=3); d = dl * d / np.linalg.norm(d)
            g, rU, rR = one(v, f, c, Q, L, crack=(int(rng.integers(len(f))), int(rng.integers(3)), d))
            clo = g.closure()
            tot = max(abs(g.V[0].real.sum() - g.V[1].real.sum()), abs(g.V[0].real.sum() - g.V[2].real.sum()))
            s_ax += int(clo > 1e-12); s_rate += int(max(rU, rR) > 1e-10); s_tot += int(tot > 1e-12)
            worst_small = min(worst_small, clo)
        print('PLANT3 %s level %d, one corner of one triangle moved by %.0e, %d plants: volumes by axis disagree over 1e-12 in a cell: %d | whole-body sums disagree: %d | rate miss over 1e-10: %d | least disagreement %.1e'
              % (name, level, dl, n, s_ax, s_tot, s_rate, worst_small))


def rounding():
    v, f, vol, L, Q = make('boxr', 0)
    base = None; dV = 0.0; clo = 0.0; rm = 0.0; dF = 0.0; lo = 0.0
    for ex in (0.0, 2e-15, -2e-15, 1e-13, -1e-13):
        for ey in (0.0, 2e-15, -2e-15):
            for ez in (0.0, 2e-15, -1e-13):
                c = np.array([7.5 + ex, 7.0 + ey, 6.75 + ez])
                g, rU, rR = one(v, f, c, Q, L)
                V = g.V[0].real
                if base is None:
                    base = (V, [d.real for d in g.dry])
                dV = max(dV, np.abs(V - base[0]).max()); clo = max(clo, g.closure()); rm = max(rm, rU, rR)
                dF = max(dF, max(np.abs(d.real - b).max() for d, b in zip(g.dry, base[1])))
                lo = min(lo, V.min(), (1 - V).min(), min(d.real.min() for d in g.dry))
    print('ROUND3 box with sides on lattice planes, 45 poses within 1e-13: largest change of a cell volume %.1e | closure %.1e | rate miss %.1e | least number %.1e | largest change of a dry face area %.1e'
          % (dV, clo, rm, lo, dF))


if __name__ == '__main__':
    name, level, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    {'path': lambda: path(name, level, n), 'plant': lambda: plant(name, level, n), 'round': rounding}[mode]()
