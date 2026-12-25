"""Arms: impulse of the force when the end of a thin wall crosses a lattice line (fixed lattice, 2-D).

mode imp: N tmode var ncross seed
  tmode 'r<val>': wall thickness val cells; 'f<val>': thickness val in box units (same wall on every lattice).
  For each crossing: old rig with the end 1e-9 cell above a line, new rig 1e-9 cell below; and the same pair mid-cell.
  Backward-Euler step from the old steady field, dt = h^2 / 2^k for a wide range of k:
    I1(dt) = dt * (F1 - Fsteady_new)      (impulse of the first step)
  Total impulse of all later steps together (exact, any dt):  J = v^T (M v_s - m_old),
  v_s the new steady field for unit body velocity, m_old the old field's moments, v the unit response.
"""
import sys, json, os
import numpy as np
from geo import wall_rig

NQ = int(os.environ.get("NQ", "10"))
KS = [-24, -12, -4, 0, 2, 4, 6, 8, 10, 12, 16, 20, 26, 34]


def main():
    arm, mode = sys.argv[1], sys.argv[2]
    a = sys.argv[3:]
    os.makedirs('out', exist_ok=True)
    f = open('out/%s.jsonl' % arm, 'w')
    N, tm, var, nc, seed = int(a[0]), a[1], a[2], int(a[3]), int(a[4])
    rng = np.random.default_rng(seed)
    h = 1.0 / N
    toh = float(tm[1:]) if tm[0] == 'r' else float(tm[1:]) * N
    for c in range(nc):
        j = int(rng.integers(int(np.ceil(0.3 * N)), int(np.floor(0.72 * N)) + 1))
        off = float(rng.uniform(0.06, 0.94 - min(toh, 0.8)))
        for where, base in (('line', j * h), ('mid', j * h + 0.37 * h)):
            Ro = wall_rig(N, var, toh, off, base + 1e-9 * h, n=NQ)
            oo = Ro.solve()
            Rn = wall_rig(N, var, toh, off, base - 1e-9 * h, n=NQ)
            parts = Rn.assemble(mass=True)
            M = parts[2]
            U = np.array([1.0, 0, 0, 0])
            m_old = Ro.moment_of(Rn, oo['uf'][:, 0], U)
            st = Rn.solve(parts=parts)
            nf = 2 * (Rn.nU + Rn.nE)
            vs = np.concatenate([st['uf'][:, 0], U])
            g = M @ vs - m_old
            J = []
            for i in range(4):
                e = np.zeros(4); e[i] = 1.0
                J.append(float(np.concatenate([st['uf'][:, i], e]) @ g))
            # size of the old field's change: mass norm of (new steady - old), by moments
            d2 = float(vs @ (M @ vs) - 2 * vs @ m_old)      # + |old|^2, not needed for the trend; kept raw
            out = dict(mode=mode, N=N, tm=tm, toh=toh, var=var, off=off, line=j, where=where, c=c, seed=seed,
                       old=float(oo['S'][0, 0]), new=float(st['S'][0, 0]), old_held=float(oo['S'][2, 0]),
                       new_held=float(st['S'][2, 0]), J=J, d2raw=d2, nU=st['nU'], nE=st['nE'], nR=st['nR'], nRold=oo['nR'],
                       nUold=oo['nU'], ks=KS, I1=[], I1h=[])
            for k in KS:
                dt = h * h / 2.0 ** k
                on = Rn.solve(rho_dt=1.0 / dt, old=(m_old, U), parts=parts)
                out['I1'].append(float(dt * (on['Fstep'][0] - st['S'][0, 0])))
                out['I1h'].append(float(dt * (on['Fstep'][2] - st['S'][2, 0])))
            f.write(json.dumps(out) + '\n')
            f.flush()
    f.close()


if __name__ == '__main__':
    main()
