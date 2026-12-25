"""2-D, a path without inertia: the body moves one coarse cell towards a column whose split comes in on the way.
Three lattices' answers at every pose: column unsplit (A), column split (B), column of strength theta(pose) (fade).
Read: D = F - F_B along the path, so that the base form's own events (the same in all three) drop out at first order.
args: seed out H m form n1,n2"""
import sys, json, numpy as np
from bf import *
from jump2d import lift, box
from fade2d import setup, fade


def main(argv):
    seed, out, H, m, form = int(argv[0]), argv[1], float(argv[2]), int(argv[3]), argv[4]
    ns = [int(v) for v in argv[5].split(',')]
    rg = np.random.default_rng(seed); R = 1.2
    ang, off = 2 * np.pi / 16 * np.arange(16) + rg.random() * 2 * np.pi, np.full(16, R)
    c0 = np.array([5.5, 5.5]) + rg.random(2)
    U = np.array([1.0, 0.0])
    b = box(c0, R, H, m)
    rA, rB = [tuple(b)], [(b[0], b[1], b[2] + 1, b[3])]
    rec = dict(seed=seed, H=H, m=m, form=form, paths=[])
    for n in ns:
        P = []
        for k in range(n + 1):
            s = k / n; c = c0 + np.array([s * H, 0.0])
            t = min(max((s - 0.25) / 0.5, 0.0), 1.0)
            SA = setup(H, rA, c, ang, off, form)[1]; SB = setup(H, rB, c, ang, off, form)[1]
            FA = np.array(SA.drag(U)[0]); FB = np.array(SB.drag(U)[0])
            Fl = np.array(fade(SB, U, t, b[2], b[1], b[3])['F'])
            Fs = np.array(fade(SB, U, t * t * (3 - 2 * t), b[2], b[1], b[3])['F'])
            P.append(dict(s=s, FA=FA[0], FB=FB[0], Fl=Fl[0], Fs=Fs[0], nb=int(SB.p.wet.sum())))
        rec['paths'].append(P)
        FB = np.array([p['FB'] for p in P]); nF = abs(FB).mean()
        arms = dict(snap=np.array([p['FA'] if p['s'] < 0.5 else p['FB'] for p in P]) - FB, linear=np.array([p['Fl'] for p in P]) - FB, smooth=np.array([p['Fs'] for p in P]) - FB)
        for a, D in arms.items():
            print('seed %d H %g m %d %s n %4d %-7s  largest change of D a move / F %.3e   second difference / F %.3e   D at start / F %.3e' % (seed, H, m, form, n, a, np.abs(np.diff(D)).max() / nF, np.abs(np.diff(D, 2)).max() / nF, abs(D[0]) / nF), flush=True)
        print('   base form on the fixed split lattice: largest change of F a move / F %.3e  second difference %.3e   wet cells change %d times' % (np.abs(np.diff(FB)).max() / nF, np.abs(np.diff(FB, 2)).max() / nF, int((np.diff([p['nb'] for p in P]) != 0).sum())), flush=True)
        json.dump(rec, open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1:])
