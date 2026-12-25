"""python tstep.py CODE CASE --h --hw --lw --out F [--what march,drag]: the steady system plus density / dt times the mass, at a fixed placement (nothing moves; the wall velocity is that of the body).
march: a free body (density 2, fluid density 1) started from rest by a constant force and torque, backward Euler, time 1, dt 1/2 .. 1/128, against 1/512 and the extrapolation.
drag: the matrix of the step for a = density / dt = 0, 1, 10, 100, 1000 (one step from rest of a body set in motion); concentric case against the exact one."""
import argparse, json, time, resource
import numpy as np, scipy.sparse as sp
from levels import Level, leaf_level
from loop import Sys, Direct
from cases import CASES


def concentric(al, a=3.0, b=7.0):
    """exact matrix (translation, spin) of (al u - lap u + grad p = 0), body moving in a fixed concentric sphere; energy read = force."""
    k = np.sqrt(al)
    # stream part F: u_r = 2 F / r cos, u_th = -(F' + F / r) sin  (F = r / 2 for a unit translation)
    # F = c1 r + c2 / r^2 + c3 i1(kr) + c4 k1(kr), scaled at b and a
    def i1(x, x0): return ((x * (np.exp(x - x0) + np.exp(-x - x0)) - (np.exp(x - x0) - np.exp(-x - x0))) / (2 * x**2))
    def di1(x, x0): return (np.exp(x - x0) - np.exp(-x - x0)) / (2 * x) - 2 * i1(x, x0) / x
    def k1(x, x0): return np.exp(x0 - x) * (1 / x + 1 / x**2)
    def dk1(x, x0): return -np.exp(x0 - x) * (1 / x + 2 / x**2 + 2 / x**3)
    B = lambda r: np.array([r, r**-2, i1(k * r, k * b), k1(k * r, k * a)])
    dB = lambda r: np.array([1, -2 * r**-3, k * di1(k * r, k * b), k * dk1(k * r, k * a)])
    c = np.linalg.solve(np.array([B(a), dB(a), B(b), dB(b)]), [a / 2, .5, 0, 0])
    F = lambda r: c @ B(r)
    d1 = lambda r: c @ dB(r)
    x = k * a
    dd = lambda f, g: (1 + 2 / x**2) * f - 2 / x * g
    d2 = c @ np.array([0, 6 / a**4, k * k * dd(i1(x, k * b), di1(x, k * b)), k * k * dd(k1(x, x), dk1(x, x))])
    # potential part (c1 r + c2 / r^2) is grad(phi), phi = 2 c1 r cos - c2 / r^2 cos, p = -al phi
    p = -al * (2 * c[0] * a - c[1] / a**2)
    srr = -p + 2 * 2 * (d1(a) / a - F(a) / a**2)
    uth = -(d1(a) + F(a) / a)
    srt = -(d2 + d1(a) / a - F(a) / a**2) - uth / a - 2 * F(a) / a**2
    tr = -2 * np.pi * a * a * (srr * 2 / 3 - srt * 4 / 3)
    G = lambda r: np.array([i1(k * r, k * b), k1(k * r, k * a)])
    dG = lambda r: np.array([k * di1(k * r, k * b), k * dk1(k * r, k * a)])
    g = np.linalg.solve(np.array([G(a), G(b)]), [1, 0])
    return tr, -8 * np.pi / 3 * a * a * (g @ dG(a) - 1 / a)


def load(code, c, h, hws, lw):
    """leaf blocks of the energy root, the mass root, the mass of the lift, rows, loads."""
    if code == 2:
        import run2
        rig, dc = run2.system(c, h, hws, lw, mass=True)
        l = leaf_level(dc)
        return l.cols, dc.D, dc.Dm, dc.Lm, l.G, dc.pj, dc.F, dc.G, dc.D0, dc.n
    import run1, mass1
    S, Lf, F, G, D0, pj = run1.system(c, h, hws, lw, 4, 8)
    nl = len(Lf.lv)
    cols, Ds = run1.blocks(Lf.D.tocsr()[:81 * nl], 81)
    Dm, Lm = mass1.mass(Lf, cols)
    return cols, Ds, Dm, Lm, Lf.B.tocsr(), pj, F, G, D0, Lf.n


class Step:
    def __init__(s, sys_, al, log):
        cols, Dk, Dm, Lm, B, pj, F, G, D0, n = sys_
        s.al, s.pj, s.G, s.cols, s.Dm, s.Lm, s.n = al, pj, G, cols, Dm, Lm, n
        D = [np.concatenate([a, np.sqrt(al) * m]) if al else a for a, m in zip(Dk, Dm)]
        s.F, s.D0 = F.copy(), D0.copy()
        if al:
            for c, m, L in zip(cols, Dm, Lm):
                s.F[c] -= al * m.T @ L
                s.D0 += al * L.T @ L
        s.S = Sys(Level(0, list(range(len(D))), cols, D, None, B, None, None, [], n), pj)
        s.X = Direct(s.S, log)
        s.U, s.p, s.info = s.X.solve(s.F, G)
        DU = s.S.l.Dx(s.U)
        E = s.D0 - s.F.T @ s.U - s.U.T @ s.F + DU.T @ DU
        s.E = (E + E.T) / 2

    def march(s, f, Mb, nt):
        dt = 1 / s.al
        u, W = np.zeros(s.n), np.zeros(6)
        A = s.E + np.diag(Mb) / dt
        for _ in range(nt):
            mo = [m @ u[c] + L @ W for c, m, L in zip(s.cols, s.Dm, s.Lm)]
            r = np.zeros((s.n, 1))
            g = Mb * W / dt + f
            for c, m, L, o in zip(s.cols, s.Dm, s.Lm, mo):
                r[c, 0] += s.al * (m.T @ o)
                g = g + s.al * (L.T @ o)
            g = g + s.U.T @ r[:, 0]
            W = np.linalg.solve(A, g)
            up, _, _ = s.X.solve(r, np.zeros((len(s.G), 1)), 6)
            u = s.U @ W + up[:, 0]
        return W


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A('code', type=int), A('case'), A('--h', type=float, default=1.), A('--hw', default='1.5,.75,.375'), A('--lw', type=float, default=1.), A('--what', default='drag,march')
    A('--nt', default='2,4,8,16,32,64,128,512'), A('--out', default='out/x.json')
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *q: print('[%6.1f]' % (time.time() - t0), *q, flush=True)
    c = CASES[a.case]
    q = load(a.code, c, a.h, [float(x) for x in a.hw.split(',') if x], a.lw)
    rec = dict(vars(a), n=q[-1], drag={}, march={})
    save = lambda: json.dump(rec, open(a.out, 'w'), indent=0, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    log('system', q[-1])
    if 'drag' in a.what:
        for al in (0., 1., 10., 100., 1000.):
            s = Step(q, al, lambda *z: None)
            r = rec['drag'][al] = dict(E=s.E, info=s.info)
            if c['ecc'] == 0 and al:
                tr, sp_ = concentric(al)
                d = np.diag(s.E)
                r.update(exact=[tr, sp_], err=[float(d[:3].mean() / tr - 1), float(d[3:].mean() / sp_ - 1)])
            s.X.free()
            log('a', al, np.diag(s.E), r.get('exact'), r.get('err'), s.info['last_corrections'][-1])
            save()
    if 'march' in a.what:
        g = np.random.default_rng(77)
        f = g.standard_normal(6) * 100
        m = 2 * 4 / 3 * np.pi * 27
        Mb = np.array([m] * 3 + [.4 * m] * 3)
        for nt in map(int, a.nt.split(',')):
            s = Step(q, float(nt), lambda *z: None)
            rec['march'][nt] = s.march(f, Mb, nt)
            s.X.free()
            log('steps', nt, rec['march'][nt])
            save()
    rec['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    save()
    log('done', rec['peak_gib'])


if __name__ == '__main__':
    main()
