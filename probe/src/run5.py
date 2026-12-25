"""Arms for the changed rig et4.py (cut at the end's level in the end's cell, band functions on the cut).
mode tipe: N toh var ncross seed  : the end at +-eps cells from a lattice line, eps = 1e-3, 1e-5, 1e-7, 1e-9; and mid-cell
mode conv: N vars                 : the same poses on every lattice (wall 0.0375 thick at x = 1.04625)
mode path: N toh var off          : the end moved through one cell
mode imp:  N toh var ncross seed  : first-step impulse at dt = h^2/2^k and the total impulse, end at +-eps
"""
import sys, json, os
import numpy as np
from geo4 import wall_rig

NQ = int(os.environ.get("NQ", "10"))


def one(N, var, toh, off, ytip):
    R = wall_rig(N, var, toh, off, ytip, n=NQ)
    o = R.solve()
    S = o['S']
    return R, o, dict(drag=float(S[0, 0]), held=float(S[2, 0]), nU=o['nU'], nE=o['nE'], nR=o['nR'], zero=o['zero'],
                      dead=o['dead'], res=o['res'])


def main():
    arm, mode = sys.argv[1], sys.argv[2]
    a = sys.argv[3:]
    os.makedirs('out', exist_ok=True)
    f = open('out/%s.jsonl' % arm, 'w')

    def rec(**kw):
        f.write(json.dumps(kw) + '\n'); f.flush()
    if mode == 'tipe':
        N, toh, var, nc, seed = int(a[0]), float(a[1]), a[2], int(a[3]), int(a[4])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        for c in range(nc):
            j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
            off = float(rng.uniform(0.06, 0.94 - min(toh, 0.8)))
            for e in (1e-3, -1e-3, 1e-5, -1e-5, 1e-7, -1e-7, 1e-9, -1e-9):
                _, _, d = one(N, var, toh, off, j * h + e * h)
                rec(mode=mode, N=N, toh=toh, off=off, var=var, line=j, e=e, c=c, seed=seed, **d)
            for e in (0.37 + 1e-7, 0.37 - 1e-7):
                _, _, d = one(N, var, toh, off, j * h + e * h)
                rec(mode=mode, N=N, toh=toh, off=off, var=var, line=j, e=e, c=c, seed=seed, mid=1, **d)
    elif mode == 'conv':
        N = int(a[0])
        for var in a[1].split(','):
            for yt in (0.41, 0.5463, 0.63, 0.5 + 1e-7, 0.5 - 1e-7):
                _, _, d = one(N, var, 0.0375 * N, 0.04625 * N, yt)
                rec(mode=mode, N=N, var=var, yt=yt, **d)
    elif mode == 'path':
        N, toh, var, off = int(a[0]), float(a[1]), a[2], float(a[3])
        h = 1.0 / N
        j = N // 2
        for q in np.linspace(-0.98, 0.98, 29):
            _, _, d = one(N, var, toh, off, j * h + q * h)
            rec(mode=mode, N=N, toh=toh, off=off, var=var, q=float(q), **d)
    elif mode == 'lat':         # N toh var ncase seed : a FACE of the wall crosses a vertical lattice line (end held mid-cell)
        N, toh, var, nc, seed = int(a[0]), float(a[1]), a[2], int(a[3]), int(a[4])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        for c in range(nc):
            j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
            fr = float(rng.uniform(0.15, 0.85))
            for kind, off0 in (('left', 0.0), ('right', 1.0 - toh)):
                for dd in (1e-3, -1e-3, 1e-5, -1e-5, 1e-7, -1e-7):
                    _, _, d = one(N, var, toh, off0 + dd, j * h + fr * h)
                    rec(mode=mode, N=N, toh=toh, var=var, kind=kind, c=c, seed=seed, dd=dd, **d)
    elif mode == 'sealed':      # N toh offs vars : the wall spans the box
        N, toh = int(a[0]), float(a[1])
        for off in map(float, a[2].split(',')):
            for var in a[3].split(','):
                _, _, d = one(N, var, toh, off, 0.0)
                rec(mode=mode, N=N, toh=toh, off=off, var=var, **d)
    elif mode == 'limp':        # impulse when a face crosses a vertical line, end mid-cell
        N, toh, var, nc, seed = int(a[0]), float(a[1]), a[2], int(a[3]), int(a[4])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        KS = [-12, 0, 4, 8, 12, 20, 30]
        for c in range(nc):
            j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
            fr = float(rng.uniform(0.15, 0.85))
            for kind, off0, sg in (('left', 0.0, 1), ('right', 1.0 - toh, -1)):
                for e in (1e-5, 1e-7):
                    Ro, oo, do = one(N, var, toh, off0 - sg * e, j * h + fr * h)
                    Rn = wall_rig(N, var, toh, off0 + sg * e, j * h + fr * h, n=NQ)
                    parts = Rn.assemble(mass=True)
                    U = np.array([1.0, 0, 0, 0])
                    m_old = Ro.moment_of(Rn, oo['uf'][:, 0], U)
                    st = Rn.solve(parts=parts)
                    vs = np.concatenate([st['uf'][:, 0], U])
                    J = float(vs @ (parts[2] @ vs - m_old))
                    I1 = []
                    for k in KS:
                        dt = h * h / 2.0 ** k
                        on = Rn.solve(rho_dt=1.0 / dt, old=(m_old, U), parts=parts)
                        I1.append(float(dt * (on['Fstep'][0] - st['S'][0, 0])))
                    rec(mode=mode, N=N, toh=toh, var=var, kind=kind, e=e, c=c, seed=seed, old=do['drag'], new=float(st['S'][0, 0]), J=J, ks=KS, I1=I1)
    elif mode == 'both':        # corner through a lattice point: both events at once, four sign pairs
        N, toh, var = int(a[0]), float(a[1]), a[2]
        h = 1.0 / N
        for j in map(int, a[3].split(',')):
            for kind, off0 in (('left', 0.0), ('right', 1.0 - toh)):
                for e in (1e-3, 1e-5, 1e-6, 1e-7):
                    for sx in (1, -1):
                        for sy in (1, -1):
                            _, _, d = one(N, var, toh, off0 + sx * e, j * h + sy * 0.6 * e * h)
                            rec(mode=mode, N=N, toh=toh, var=var, line=j, kind=kind, e=e, sx=sx, sy=sy, **d)
    elif mode == 'close':       # the opening closes on the box
        N, toh, off = int(a[0]), float(a[1]), float(a[2])
        h = 1.0 / N
        for var in a[3].split(','):
            for g in (0.5, 0.2, 0.1, 3e-2, 1e-2, 1e-3, 1e-4, 1e-6, 0.0):
                _, _, d = one(N, var, toh, off, g * h)
                rec(mode=mode, N=N, toh=toh, off=off, var=var, g=g, **d)
    elif mode == 'pathx':       # the wall moved sideways through one cell and a half, end held
        N, toh, var, fr = int(a[0]), float(a[1]), a[2], float(a[3])
        h = 1.0 / N
        for q in np.linspace(-0.75, 0.78, 35):
            _, _, d = one(N, var, toh, float(q), (N // 2 + fr) * h)
            rec(mode='path', N=N, toh=toh, off='x', var=var, q=float(q), **d)
    elif mode == 'imp':
        N, toh, var, nc, seed = int(a[0]), float(a[1]), a[2], int(a[3]), int(a[4])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        KS = [-12, 0, 4, 8, 12, 20, 30]
        for c in range(nc):
            j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
            off = float(rng.uniform(0.06, 0.94 - min(toh, 0.8)))
            for where, base, e in (('line', j * h, 1e-3), ('line', j * h, 1e-5), ('line', j * h, 1e-7), ('mid', j * h + 0.37 * h, 1e-7)):
                Ro, oo, do = one(N, var, toh, off, base + e * h)
                Rn = wall_rig(N, var, toh, off, base - e * h, n=NQ)
                parts = Rn.assemble(mass=True)
                U = np.array([1.0, 0, 0, 0])
                m_old = Ro.moment_of(Rn, oo['uf'][:, 0], U)
                st = Rn.solve(parts=parts)
                vs = np.concatenate([st['uf'][:, 0], U])
                J = float(vs @ (parts[2] @ vs - m_old))
                I1 = []
                for k in KS:
                    dt = h * h / 2.0 ** k
                    on = Rn.solve(rho_dt=1.0 / dt, old=(m_old, U), parts=parts)
                    I1.append(float(dt * (on['Fstep'][0] - st['S'][0, 0])))
                rec(mode=mode, N=N, toh=toh, var=var, off=off, line=j, where=where, e=e, c=c, seed=seed, old=do['drag'],
                    new=float(st['S'][0, 0]), J=J, ks=KS, I1=I1)
    f.close()


if __name__ == '__main__':
    main()
