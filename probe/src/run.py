"""Arms: thin wall on a fixed lattice. Each arm writes json lines to out/<arm>.jsonl."""
import sys, json, os, time
import numpy as np
from geo import wall_rig

NQ = int(os.environ.get("NQ", "10"))


def rec(f, **kw):
    f.write(json.dumps(kw) + '\n')
    f.flush()


def one(N, var, toh, off, ytip, **kw):
    R = wall_rig(N, var, toh, off, ytip, n=NQ, **kw)
    o = R.solve()
    S = o['S']
    return R, o, dict(drag=float(S[0, 0]), held=float(S[2, 0]), heldy=float(S[3, 0]), nU=o['nU'], nE=o['nE'], nR=o['nR'],
                      zero=o['zero'], dead=o['dead'], res=o['res'], nch=R.nch)


def main():
    arm, mode = sys.argv[1], sys.argv[2]
    os.makedirs('out', exist_ok=True)
    f = open('out/%s.jsonl' % arm, 'w')
    a = sys.argv[3:]
    if mode == 'sealed':        # N tohs offs vars
        N = int(a[0])
        for toh in map(float, a[1].split(',')):
            for off in map(float, a[2].split(',')):
                for var in a[3].split(','):
                    t0 = time.time()
                    _, _, d = one(N, var, toh, off, 0.0)
                    rec(f, mode=mode, N=N, toh=toh, off=off, var=var, sec=time.time() - t0, **d)
    elif mode == 'tip':         # N toh var ncross seed
        N, toh, var, nc, seed = int(a[0]), float(a[1]), a[2], int(a[3]), int(a[4])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        for c in range(nc):
            j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
            off = float(rng.uniform(0.06, 0.94 - min(toh, 0.8)))
            eps = [1e-9, -1e-9, 1e-6, -1e-6] + ([1e-3, -1e-3] if c < 8 else [])
            for e in eps:
                _, _, d = one(N, var, toh, off, j * h + e * h)
                rec(f, mode=mode, N=N, toh=toh, off=off, var=var, line=j, e=e, c=c, **d)
    elif mode == 'edge':        # N toh var ncase seed : the inner side of the zone (2.5 cells) crosses a lattice line
        N, toh, var, nc, seed = int(a[0]), float(a[1]), a[2], int(a[3]), int(a[4])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        for c in range(nc):
            j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
            fr = float(rng.uniform(0.15, 0.4))
            for kind, off0, y0 in (('xin', 0.5 - toh / 2, j * h + fr * h), ('yin', 0.2 + 0.3 * fr, j * h + 0.5 * h)):
                for dd in (1e-3, 1e-6, -1e-6, -1e-3):
                    if kind == 'xin':
                        off, yt = off0 + dd, y0
                    else:
                        off, yt = off0, y0 + dd * h
                    _, _, d = one(N, var, toh, off, yt)
                    rec(f, mode=mode, N=N, toh=toh, var=var, kind=kind, c=c, dd=dd, off=off, yt=yt, **d)
    elif mode == 'conv':        # N vars : the same physical poses on every lattice (wall 0.0375 thick at x = 1.04625)
        N = int(a[0])
        for var in a[1].split(','):
            for yt in (0.41, 0.5463, 0.63, 0.5 + 1e-7, 0.5 - 1e-7):
                _, _, d = one(N, var, 0.0375 * N, 0.04625 * N, yt)
                rec(f, mode=mode, N=N, var=var, yt=yt, **d)
    elif mode == 'conv2':       # N vars : a wall 0.01 thick at x = 1.04625 (thinner than a cell and inside one column at N 8, 16, 32)
        N = int(a[0])
        for var in a[1].split(','):
            for yt in (0.41, 0.5463, 0.63, 0.5 + 1e-7, 0.5 - 1e-7):
                _, _, d = one(N, var, 0.01 * N, 0.04625 * N, yt)
                rec(f, mode='conv', N=N, var=var, yt=yt, **d)
    elif mode == 'lat':         # N toh var ncase seed : a FACE of the wall crosses a vertical lattice line (tip held mid-cell)
        N, toh, var, nc, seed = int(a[0]), float(a[1]), a[2], int(a[3]), int(a[4])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        for c in range(nc):
            j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
            fr = float(rng.uniform(0.15, 0.85))
            for kind, off0 in (('left', 0.0), ('right', 1.0 - toh)):
                for dd in (1e-3, 1e-6, 1e-9, -1e-9, -1e-6, -1e-3):
                    _, _, d = one(N, var, toh, off0 + dd, j * h + fr * h)
                    rec(f, mode=mode, N=N, toh=toh, var=var, kind=kind, c=c, dd=dd, **d)
    elif mode == 'path':        # N toh var off
        N, toh, var, off = int(a[0]), float(a[1]), a[2], float(a[3])
        h = 1.0 / N
        j = N // 2
        for q in np.linspace(-0.98, 0.98, 29):
            _, _, d = one(N, var, toh, off, j * h + q * h)
            rec(f, mode=mode, N=N, toh=toh, off=off, var=var, q=float(q), **d)
    elif mode == 'seal':        # N toh vars : the opening under the tip closes
        N, toh = int(a[0]), float(a[1])
        for var in a[2].split(','):
            for g in (0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4, 1e-6, 1e-9, 0.0):
                _, _, d = one(N, var, toh, 0.37, g / N)
                rec(f, mode=mode, N=N, toh=toh, var=var, g=g, **d)
    elif mode == 'kicklat':     # N toh var seed : one backward-Euler step, a FACE of the wall across a lattice line, and across nothing
        N, toh, var, seed = int(a[0]), float(a[1]), a[2], int(a[3])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        for c in range(3):
            yt = (int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1)) + float(rng.uniform(0.15, 0.85))) * h
            for where, off0 in (('left', 0.0), ('right', 1.0 - toh), ('mid', 0.41)):
                for sg in (1, -1):
                    Ro, oo, do = one(N, var, toh, off0 + sg * 1e-9, yt)
                    Rn = wall_rig(N, var, toh, off0 - sg * 1e-9, yt, n=NQ)
                    parts = Rn.assemble(mass=True)
                    U = np.array([0, 0, 0, 0.0]); U[0] = 1.0
                    m_old = Ro.moment_of(Rn, oo['uf'][:, 0], U)
                    st = Rn.solve(parts=parts)
                    for k in range(9):
                        dt = h * h / 2 ** k
                        on = Rn.solve(rho_dt=1.0 / dt, old=(m_old, U), parts=parts)
                        rec(f, mode='kick', N=N, toh=toh, var=var, off=off0, line=c, where=where + '+-'[sg < 0], dt=dt, F=float(on['Fstep'][0]),
                            Fheld=float(on['Fstep'][2]), steady=float(st['S'][0, 0]), steady_held=float(st['S'][2, 0]), old=do['drag'])
    elif mode == 'chain':       # N toh vars fs : strip width against opening
        N, toh = int(a[0]), float(a[1])
        for ff in map(float, a[3].split(',')):
            for var in a[2].split(','):
                for w in (1e-9, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, .1, .3):
                    _, _, d = one(N, var, toh, w, (int(a[4]) + ff) / N)
                    rec(f, mode=mode, N=N, toh=toh, var=var, line=int(a[4]), ff=ff, w=w, **d)
    elif mode == 'kick':        # N toh var seed : one backward-Euler step across a line, and across nothing
        N, toh, var, seed = int(a[0]), float(a[1]), a[2], int(a[3])
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        for c in range(3):
            j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
            off = float(rng.uniform(0.06, 0.94 - min(toh, 0.8)))
            for where, base in (('line', j * h), ('mid', j * h + 0.37 * h)):
                Ro, oo, do = one(N, var, toh, off, base + 1e-9 * h)
                Rn = wall_rig(N, var, toh, off, base - 1e-9 * h, n=NQ)
                parts = Rn.assemble(mass=True)
                U = np.array([1.0, 0, 0, 0])
                m_old = Ro.moment_of(Rn, oo['uf'][:, 0], U)
                st = Rn.solve(parts=parts)
                for k in range(int(os.environ.get('NDT', '9'))):
                    dt = h * h / 2 ** k
                    on = Rn.solve(rho_dt=1.0 / dt, old=(m_old, U), parts=parts)
                    rec(f, mode=mode, N=N, toh=toh, var=var, off=off, line=j, where=where, dt=dt, F=float(on['Fstep'][0]),
                        Fheld=float(on['Fstep'][2]), steady=float(st['S'][0, 0]), steady_held=float(st['S'][2, 0]), old=do['drag'])
    f.close()


if __name__ == '__main__':
    main()
