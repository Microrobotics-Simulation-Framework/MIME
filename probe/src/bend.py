"""Static bending of a strip clamped at one end, length 1, pulled across at the other end by an even dead load. python bend.py OUT kind,kind t,t ny,ny load,load [lam= asp= jit= nq= el=]
load: tip angle that the beam formula gives (P L^2 / 2EI). asp: length of a square over its height. Prints tip shift over the finest value (reference: T7, 8 across, or ref=)."""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from el import Solid, strip
def solve(kind, t, ny, loads, lam=1.5, asp=1., jit=0., nq=0, el=.1, seed=0):
    nx = max(2, int(round(ny / t / asp))); X, T = strip(1., t, nx, ny, kind, jit, seed); S = Solid(X, T, kind, 1., 1., lam, 1., el, nq); x = S.X - S.X.min(0); n2 = 2 * S.N; fix = np.repeat(x[:, 0] < 1e-9, 2); fr = np.flatnonzero(~fix); end = np.flatnonzero(x[:, 0] > 1 - 1e-9); end = end[np.argsort(x[end, 1])]; w = np.zeros(S.N)
    if kind in ('T3', 'E3'):
        for a, b in zip(end[:-1], end[1:]): w[[a, b]] += .5 * (x[b, 1] - x[a, 1])
    else:
        for a, m, b in zip(end[:-2:2], end[1::2], end[2::2]): w[[a, m, b]] += np.array([1, 4, 1]) / 6 * (x[b, 1] - x[a, 1])
    E = 4 * (1 + lam) / (2 + lam); EI = E * t ** 3 / 12; y = np.zeros(n2); out = []; p0 = 0.
    for L in loads:
        for p in np.linspace(p0, L, max(2, int(np.ceil((L - p0) / .1)) + 1))[1:]:
            F = np.zeros(n2); F[1::2] = p * 2 * EI * w / t
            for it in range(40):
                f, K = S.force(y, y, ((0, 1.),), geo=True); R = (F - f)[fr]; d = np.zeros(n2); d[fr] = spl.spsolve(K[fr][:, fr].tocsc(), R); al = 1.; e0 = S.energy(y) - F @ y
                while al > 1e-6 and not S.energy(y + al * d) - F @ (y + al * d) <= e0 + 1e-13 * (1 + abs(e0)): al /= 2
                y = y + al * d
                if abs(d).max() < 1e-10: break
            else: return out + [None]
        p0 = L; u = y.reshape(-1, 2); out.append(dict(tip=float(w @ u[:, 1] / t), tipx=float(w @ u[:, 0] / t), E=S.energy(y), jmin=S.jmin(y), jall=S.jall(y), it=it + 1, beam=float(p * 2 / 3), N=S.N))
    return out
if __name__ == '__main__':
    kinds, ts, nys, loads = [z.split(',') for z in sys.argv[2:6]]; kw = {k: float(v) for k, v in (z.split('=') for z in sys.argv[6:])}; kw = {k: int(v) if k in ('nq', 'seed') else v for k, v in kw.items()}; loads = [float(z) for z in loads]; res = []; rn = int(kw.pop('ref', 8)); rk = dict(lam=kw.get('lam', 1.5), el=kw.get('el', .1), nq=0)
    for t in map(float, ts):
        r0 = solve('T7', t, rn // 2, loads, **rk); r1 = solve('T7', t, rn, loads, **rk)
        m = min(len([z for z in r if z]) for r in (r0, r1)); r0, r1 = r0[:m], r1[:m]
        for i, L in enumerate(loads[:m]): print('t %.3g load %g reference tip %.6f x %.6f own change %.1e, over beam %.4f' % (t, L, r1[i]['tip'], r1[i]['tipx'], r1[i]['tip'] / r0[i]['tip'] - 1, r1[i]['tip'] / r1[i]['beam']), flush=True)
        for k in kinds:
            for ny in map(int, nys):
                o = solve(k, t, ny, loads, **kw); res.append(dict(kind=k, t=t, ny=ny, loads=loads, kw=kw, out=o, ref=r1, ref0=r0)); print('t %.3g %-4s across %d nodes %5d' % (t, k, ny, o[0]['N'] if o[0] else 0), kw, ' '.join('load %g: %+.2f %% jmin %.2f all %.2f;' % (L, 100 * (z['tip'] / r['tip'] - 1), z['jmin'], z['jall']) if z else 'load %g: stops;' % L for L, z, r in zip(loads[:m], o + [None] * 9, r1)), flush=True)
    if sys.argv[1] != '-': json.dump(res, open(sys.argv[1] + '.json', 'w'))
