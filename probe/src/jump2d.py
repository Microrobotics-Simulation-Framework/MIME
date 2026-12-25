"""2-D, at rest: the change of the steady drag when the edge of a refined region moves by one cell, the body fixed.
A 16-sided body (radius 1.2) in a closed 12 x 12 box; the refined region is the body's bounding box plus a margin of m cells.
args: seed out [Hs]"""
import sys, json, time, numpy as np
from bf import *

Q = Quad(8)


def lift(me):
    x, y = me.xy[:, 0] * me.q, me.xy[:, 1] * me.q
    g = lambda v: np.minimum(np.minimum(v, 12 - v), 1.0)
    me.psi = g(x) * (2 - g(x)) * g(y) * (2 - g(y)); me.psil = np.stack([me.T[n] @ me.psi[me.Tid[n]] for n in range(me.nl)])
    me.psi1 = (np.abs(me.psil - 1) < 1e-14).all(1)


def solve(H, regs, c, ang, off, U, form):
    n = int(round(12 / H))
    me = Mesh(n, n, regs, H); lift(me)
    S = Sys(Pose(me, [polybody(c, ang, off)], 1.0, form), Q, {})
    F, v, lam = S.drag(U)
    mom = np.array([S.i1 @ v.reshape(-1, 2)[:, k] for k in range(2)])      # int of the fluid's velocity field (lifted part)
    return np.array(F), mom, S.nk, S.res


def box(c, R, h, m):
    """cells of size h covering the body's bounding box plus m cells: (i0, j0, i1, j1)"""
    return [int(np.floor((c[0] - R) / h)) - m, int(np.floor((c[1] - R) / h)) - m, int(np.ceil((c[0] + R) / h)) + m, int(np.ceil((c[1] + R) / h)) + m]


def main(argv):
    seed, out = int(argv[0]), argv[1]
    Hs = [float(v) for v in argv[2].split(',')] if len(argv) > 2 else [1.0, 0.5, 0.25]
    form = argv[3] if len(argv) > 3 else 'none'
    rg = np.random.default_rng(seed)
    R = 1.2
    ang, off = 2 * np.pi / 16 * np.arange(16) + rg.random() * 2 * np.pi, np.full(16, R)
    c = np.array([5.5, 5.5]) + rg.random(2)
    th = rg.random() * 2 * np.pi; U = np.array([np.cos(th), np.sin(th)])
    rec = []
    for H in Hs:
        cases = []
        for m in (1, 2, 3, 4):                                     # two levels: one region, margin m coarse cells
            b = box(c, R, H, m)
            cases.append(('L2', m, 'base', [tuple(b)]))
            cases.append(('L2', m, 'x1+', [(b[0], b[1], b[2] + 1, b[3])]))       # a column enters on one side
            cases.append(('L2', m, 'x0+', [(b[0] + 1, b[1], b[2], b[3])]))       # a column leaves on the other
        bo = box(c, R, H, 4)
        for m in (1, 2, 4):                                        # three levels: outer margin 4 coarse cells, inner margin m cells of level 1
            b = box(c, R, H / 2, m)
            cases.append(('L3', m, 'base', [tuple(bo), tuple(b)]))
            cases.append(('L3', m, 'x1+', [tuple(bo), (b[0], b[1], b[2] + 1, b[3])]))
            cases.append(('L3', m, 'x0+', [tuple(bo), (b[0] + 1, b[1], b[2], b[3])]))
        cases.append(('L1', 0, 'base', []))
        base = {}
        for nest, m, var, regs in cases:
            t = time.time()
            F, mom, nk, res = solve(H, regs, c, ang, off, U, form)
            r = dict(seed=seed, H=H, nest=nest, m=m, var=var, F=F.tolist(), mom=mom.tolist(), nk=nk, res=res, U=U.tolist(), form=form)
            if var == 'base':
                base[(nest, m)] = (F, mom)
            else:
                F0, m0 = base[(nest, m)]
                r['dF'] = float(np.linalg.norm(F - F0) / np.linalg.norm(F0)); r['dmom'] = float(np.linalg.norm(mom - m0))
            rec.append(r)
            print('seed %d H %g %s m %d %-4s  drag %.8f  dF/F %.2e  dmom %.2e  nk %d res %.0e  sec %.0f' % (seed, H, nest, m, var, -F @ U, r.get('dF', 0), r.get('dmom', 0), nk, res, time.time() - t), flush=True)
        json.dump(rec, open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1:])
