"""births in motion on a time ladder: from rest 0.03 before the event, steps shrinking to dt, 12 equal steps before the event's step and 6 after.
Spike = misfit of the force at the event's steps (against the cubic through its neighbours).  args: seed body which(i-j) forms rungs(dt,dt..) out [H=1]"""
import sys, json, time, numpy as np
from bf import *
from audit import BOD, events
from mot import setup, births, misfit


def times(dt, T=0.03, pre=12, post=6, ph=0.37):
    """end times of the steps; the event (time 0) lies in the step ending at ph dt"""
    b = [ph * dt - k * dt for k in range(pre, -1, -1)]; a = [b[0]]; h = dt
    while a[-1] > -T:
        h = min(h * 1.5, 2e-3); a.append(a[-1] - h)
    return a[::-1] + b[1:] + [ph * dt + k * dt for k in range(1, post + 1)], pre


def drive(m, tt):
    """Motion.run with given times"""
    U = m.U; po = m.pose(tt[0]); co = {n: np.zeros((len(po.gather(n)[0]), 2)) for n in np.where(po.wet)[0]}; Uo = np.zeros(2); F = []; um = []; res = []; M = m.mesh
    for t0, t in zip(tt[:-1], tt[1:]):
        rr = m.rho / (t - t0); p = m.pose(t); S = Sys(p, m.quad, m.cache); L, tot = m.oldload(S, po, co, Uo)
        v, lam = S.solve(rr * (L - np.outer(S.i1, U).ravel()) - m.mu * (U @ S.kpsi), -(S.gpsi @ U), rr, m.mu); vv = v.reshape(-1, 2)
        pp = sum(M.psil[p.leaf[n]] @ S.element(n, m.cache, None)['M'][:9, :9] @ M.psil[p.leaf[n]] if not M.psi1[p.leaf[n]] else S.area[n] for n in np.where(p.wet)[0])
        F.append([-(rr * (pp * U[c] + S.i1 @ vv[:, c] - tot[c]) + m.mu * (S.kpsi[c] @ v + S.kpp[c] @ U) + lam @ S.gpsi[:, c]) for c in range(2)])
        um.append(m_umax(m)); res.append(S.res); co = m.coefs(p, v); po = p; Uo = U
    return np.array(F), um, res


def m_umax(m):
    return float(m.umax[0])


if __name__ == '__main__':
    seed, bname, (a, b), forms, dts, out = int(sys.argv[1]), sys.argv[2], map(int, sys.argv[3].split('-')), sys.argv[4].split(','), [float(x) for x in sys.argv[5].split(',')], sys.argv[6]
    H = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0; me, body, c0, dr = setup(seed, bname if bname != 'flat' else 'square')
    if H != 1:
        s = int(round(1 / H)); me = Mesh(14 * s, 14 * s, [tuple(v * s for v in r) for r in ((4, 4, 8, 9), (10, 10, 14, 14))], H); X, Y = me.xy[:, 0] * me.q, me.xy[:, 1] * me.q
        g = lambda v: np.minimum(np.minimum(v, 14 - v), 1.0); me.psi = g(X) * (2 - g(X)) * g(Y) * (2 - g(Y)); me.psil = np.stack([me.T[n] @ me.psi[me.Tid[n]] for n in range(me.nl)]); me.psi1 = (np.abs(me.psil - 1) < 1e-14).all(1)
    bl = births(me, body, c0, dr, gap=0.0151 * H * H)[a:b]; t1 = time.time()
    if bname == 'flat':                                       # one side of the body along (or 1e-3 off) the lattice: a row of cells is born at s = 0; seed: size, place, side 1e-3 off when odd, levels when seed % 4 > 1
        rg = np.random.default_rng(seed); me = Mesh(14, 14, ((4, 4, 8, 9),) if seed % 4 > 1 else ()); off = rg.uniform(0.9, 1.5, 4); body = (np.pi / 2 * np.arange(4) + 1e-3 * (seed % 2), off)
        dr = np.array([1.0, 0.0]); c0 = np.array([rg.integers(5, 7) + off[2], 6.2 + rg.random()]); bl = [(0.0, 1.0, ['row'], seed % 4 > 1)]
    with open(out, 'w') as fo:
        for i, (s, g, n, hang) in enumerate(bl):
            for dt in dts:
                if 30 * dt > g: continue                              # no other event within six steps
                tt, pre = times(dt)
                for fm in forms:
                    m = Motion(me, body, c0 + s * dr, 5 * dr, 1.0, 1.0, fm.split('/')[0], split='/' in fm); F, um, res = drive(m, tt); k = len(tt) - 2 - 6; mf = np.linalg.norm(misfit(F), axis=1); fn = float(np.linalg.norm(F[k]))
                    r = dict(seed=seed, body=bname, H=H, i=a + i, s=float(s), gap=float(g), born=n, hang=bool(hang), dt=dt, form=fm, F=fn, spike=float(mf[k - 2:k + 3].max() / fn), base=float(max(mf[k - 5:k - 3].max(), mf[k + 3:k + 5].max()) / fn), umax=max(um), res=max(res), Fs=F[k - 6:].tolist())
                    fo.write(json.dumps(r) + '\n'); fo.flush(); print(seed, bname, a + i, 'H %g hang %d dt %.1e %-5s spike %.2e base %.1e umax %.1f res %.0e  %.0f s' % (H, hang, dt, fm, r['spike'], r['base'], r['umax'], r['res'], time.time() - t1), flush=True)
