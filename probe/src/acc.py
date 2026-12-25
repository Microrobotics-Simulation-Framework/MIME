"""python acc.py case seed0 seed1 : errors against finer or graded lattices"""
import f2, f3, rep, numpy as np, sys, json
from ev import cap
FORMS = [('P', 0, None), ('F', .1, None), ('F', .1, 'R3'), ('F', .01, 'R3'), ('F', 1., 'R3'), ('F', 10., 'R3'), ('F', .1, 'R2')]
ONE = [('P', 0, None, None), ('P', 0, None, 0), ('F', .1, 'R3', None), ('B', .1, 'R3', 0), ('B', .1, 'R3', .1), ('B', .01, 'R3', .01), ('B', .01, 'R3', 1.), ('F', .01, 'R3', None), ('F', .1, None, None), ('B', 1., 'R3', 1.), ('B', .1, 'R3', 1.), ('B', .1, 'R3', 10.)]      # 4th: unknowns split by side (0: no tie; >0: tied)
def run(b, N, f, **k):
    if len(f) > 3: R, S = f3.drag(b, N=N, form=f[0], gam=f[1], pairtie=getattr(rep, f[2]) if f[2] else None, split=f[3] is not None, ftie=rep.fties(f[3]) if f[3] else None, **k); return R, S
    R, S = f2.drag(b, N=N, form=f[0], gam=f[1], pairtie=getattr(rep, f[2]) if f[2] else None, **k); return R, S
def name(f): return f[0] + (':%g' % f[1] if f[1] else '') + ('+' + f[2] if f[2] else '') + ('' if len(f) < 4 or f[3] is None else '/s%g' % f[3])
def err(R, Q): s = np.sqrt(np.outer(Q.diagonal(), Q.diagonal())); return float(np.abs((R - Q) / s).max())
def graded(pts, L, n0, r, fine):
    """lines growing by the factor r away from the given points, smallest cell fine, largest L / n0"""
    pts = sorted({0.0, L} | set(pts)); x = [0.0]
    want = lambda s: min(L / n0, min(max(fine, (r - 1) * abs(s - p)) for p in pts))
    out = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        s = a; loc = [a]
        while s < b: s += want(s + 1e-15); loc.append(s)
        loc = np.array(loc); loc = a + (loc - a) * (b - a) / (loc[-1] - a); out += list(loc[1:])
    return np.array(out)
def pose(rng):
    k = rng.choice(['disc', 'ell', 'box', 'two']); c = rng.uniform(.38, .62, 2)
    if k == 'disc': return k, [f2.disc(c, rng.uniform(.1, .22), 64, rng.uniform(0, .1))]
    if k == 'ell': return k, [f2.rot(f2.disc(c, rng.uniform(.15, .24), 64, 0, a=rng.uniform(.07, .12)), c, rng.uniform(0, 3))]
    if k == 'box': return k, [f2.box(c, rng.uniform(.1, .18), rng.uniform(.06, .15), rng.uniform(0, 1.5))]
    a = rng.uniform(0, 3); e = np.array([np.cos(a), np.sin(a)]); return k, [f2.disc(c - .16 * e, .11, 64, .02), f2.disc(c + .16 * e, .13, 64, .05)]
if __name__ == '__main__':
    case, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); Ns = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '8,16,32').split(',')]
    for s in range(s0, s1):
        rng = np.random.default_rng(1000 + s)
        if case == 'pose':
            k, b = pose(rng); NR = int(sys.argv[5]) if len(sys.argv) > 5 else 80; Q = run(b, NR, FORMS[0])[0]; Q2 = run(b, NR, FORMS[0], hw=.6 / NR)[0]; print('REF', case, s, k, 'own err %.1e' % err(Q, Q2), flush=True)
            for N in Ns:
                for f in FORMS: R, S = run(b, N, f); print('A', case, s, k, N, name(f), '%.4e' % err(R, Q), 'res %.0e' % S.res, flush=True)
        if case == 'film':      # a disc over the floor, gap in cells of N = 8
            gc = [1, .3, .1, .03, .01, .003, .001][s]
            for N in Ns:
                g = gc / N; r = .2; x = .47; p = f2.disc((x, 0), r, 256, .004); p = p + [0, g - p[:, 1].min()]; w = np.sqrt(2 * r * g)
                ref = []
                for q in (1, 2):
                    xl = graded([x], 1., 14 * q, 1.35 if q == 1 else 1.17, w / 4 / q); k_ = 1.35 if q == 1 else 1.17; yl = np.r_[np.linspace(0, g, 2 * q + 1), g + graded([0.0, 2 * r], 1. - g, 14 * q, k_, g / 2 / q)[1:]]
                    ref.append(run([p], None, FORMS[0], lines=(xl, yl), hw=g)[0])
                Q = ref[1]; print('REF', case, gc, N, 'own err %.1e' % err(ref[0], Q), np.diag(Q), len(xl), len(yl), flush=True)
                for f in FORMS: R, S = run([p], N, f); print('A', case, gc, 'film', N, name(f), '%.4e' % err(R, Q), 'yy %.4f' % (R[1, 1] / Q[1, 1]), 'xx %.4f' % (R[0, 0] / Q[0, 0]), 'res %.0e' % S.res, flush=True)
        if case == 'piston':    # a block that nearly fills the box, two straight slots; the volume it pushes is given
            gc = [1, .3, .1, .03, .01, .003, .001][s]
            for N in Ns:
                g = gc / N; p = f2.box((.5, .5), .5 - g, .23); G1 = 1.07 * g; m = G1 + graded([0.0, 1 - 2 * G1], 1 - 2 * G1, 24, 1.25, g / 4); a_ = g * np.array([0, .27, .5, .73]); xl = np.r_[a_, m, 1 - a_[::-1]]
                yl = graded([.27 - .04 * g, .73 + .04 * g], 1., 24, 1.25, g / 4); Q = run([p], None, FORMS[0], lines=(xl, yl), hw=g)[0]; lub = 12 * .46 / (2 * g ** 3) * (1 - 2 * g) ** 2
                print('REF', case, gc, N, 'yy %.5e lubrication %.5e' % (Q[1, 1], lub), flush=True)
                for f in FORMS: R, S = run([p], N, f); print('A', case, gc, 'slot', N, name(f), 'yy %.4f' % (R[1, 1] / Q[1, 1]), 'res %.0e' % S.res, flush=True)
        if case in ('tip', 'pose1', 'seal1'):
            if case == 'pose1': k, b = pose(rng); mv = (0,)
            elif case == 'seal1': k = 'seal'; mv = (0, 1); b = [f2.disc((.24, .5), .13, 64, .02), f2.disc((.77, .48), .12, 64, .05), f2.box((.503, .5), [1e-4, .01, .05][s % 3] / 2, 1.5, [0, .075, .175][s // 3 % 3])]
            else:
                k = 'tip'; mv = (0,); q = f2.box((0, 0), rng.choice([.001, .01, .04]) / 2, .8, rng.uniform(-.4, .4)); q = q - q[q[:, 1].argmin()] + [rng.uniform(.4, .6), rng.uniform(.15, .6)]; b = [f2.disc((.24, rng.uniform(.3, .6)), .11, 64, .02), q]
            if case != 'seal1': NR = int(sys.argv[5]) if len(sys.argv) > 5 else 72; Q = run(b, NR, ONE[1], moving=mv)[0]; print('REF', case, s, 'own err %.1e' % err(Q, run(b, NR, ONE[0], moving=mv)[0]), 'to 3/4: %.1e' % err(run(b, NR * 3 // 4, ONE[1], moving=mv)[0], Q), flush=True)
            for N in Ns:
                for f in ONE:
                    R, S = run(b, N, f, moving=mv)
                    if case == 'seal1': d = np.sqrt(R.diagonal()); v = np.abs(R / np.outer(d, d))[:3, 3:].max()
                    else: v = err(R, Q)
                    print('A', case, s, k, N, name(f), '%.4e' % v, 'res %.0e' % S.res, flush=True)
        if case == 'seal':      # discs in two chambers parted by a thin wall that goes through the whole box: the coupling must be 0
            ang = [0, .3, .15, .7][s % 4]; t = [1e-4, .01, .05][s // 4 % 3]; b0 = [f2.disc((.24, .5), .13, 64, .02), f2.disc((.77, .48), .12, 64, .05), f2.box((.503, .5), t / 2, 1.5, ang * .25)]
            for N in Ns:
                for sp in (False, True):
                    for f in FORMS:
                        if sp and f[2] == 'R2': continue
                        R, S = run(b0, N, f, moving=(0, 1), split=sp); d = np.sqrt(R.diagonal()); c = np.abs(R / np.outer(d, d))[:3, 3:].max()
                        print('A', case, '%g/%g' % (ang, t), 'split' if sp else 'one', N, name(f), 'coupling %.2e' % c, 'R11 %.5f' % R[0, 0], 'res %.0e' % S.res, flush=True)
