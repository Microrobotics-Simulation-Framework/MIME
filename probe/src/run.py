"""arms: rest | dense | shift | dig. Prints one line a variant."""
import sys, time, numpy as np
from skin import *
def say(*a): print(*a, flush=True)
V = {'shl4': dict(share=2, layers=(.5, .125, .03125, .0078125)), 'shcl4': dict(share=2, cop=1, layers=(.5, .125, .03125, .0078125)), 'shl4_h2': dict(share=2, layers=(.5, .125, .03125, .0078125), h=.5), 'coplad2lay4': None,
     'sh1': dict(share=1), 'sh1_h2': dict(share=1, h=.5), 'sh2': dict(share=2), 'shc': dict(share=2, cop=1), 'shl': dict(share=2, layers=(.5, .125)), 'shcl1': dict(share=2, cop=1, layers=(.5,)), 'lean': dict(share=2, cop=1, layers=(.5, .125)), 'lean3': dict(share=2, cop=1, layers=(.5, .125, .0625)), 'shc_h2': dict(share=2, cop=1, h=.5),
     'one': {}, 'lad2': dict(lad=2), 'lad3': dict(lad=3), 'lad4': dict(lad=4), 'beta': dict(beta=.5), 'one_h2': dict(h=.5), 'lad2_h2': dict(h=.5, lad=2), 'one_h4': dict(h=.25), 'cop': dict(cop=1), 'coplad2': dict(cop=1, lad=2), 'cap.5': dict(cap=.5), 'cap2': dict(cap=2.), 'cap.5_h2': dict(cap=.5, h=.5), 'cap.25_h4': dict(cap=.25, h=.25), 'lad3_h2': dict(h=.5, lad=3), 'coplad3': dict(cop=1, lad=3), 'coplad2_h2': dict(cop=1, lad=2, h=.5), 'face': dict(face=1),
     'lay2': dict(layers=(.5, .125)), 'lay3': dict(layers=(.5, .125, .03125)), 'lay4': dict(layers=(.5, .125, .03125, .0078125)), 'coplay3': dict(layers=(.5, .125, .03125), cop=1), 'coplay4': dict(layers=(.5, .125, .03125, .0078125), cop=1), 'lay3_h2': dict(layers=(.5, .125, .03125), h=.5)}
def main(kind, l, t, gap, ang, a, names, q=.6, W0=6., H0=4.5):
    gap = None if gap == 'none' else float(gap); a = float(a); q = float(q); sc = scene(float(l), float(t), gap, float(ang), W0, H0, a); Q = np.array(sc['bodies'][0]['poly']); flex = int(float(t) > 0 and float(l)/float(t) > 5 and float(ang) == 0); m = 5 if flex else 3
    R = [truth(sc, z, m, a) for z in (1.5*q, q)]; say('scene', l, t, gap, ang, 'a', a, 'truth own', err(*R), 'diag', [float('%.5g' % z) for z in np.diag(R[1])]); R = R[1]
    for nm in names.split(','):
        nm, *o = nm.split('@'); off = [(.37, .21)] if kind != 'shift' else [(.37, .21), (.37+1/6, .21), (.7, .4), (.05, .9), (.87, .6), (.2, .55)]; Z = []
        for of in off:
            for qq in ((q, ) if kind == 'shift' else (1.5*q, q)):
                p = Pts(sc, qq); t0 = time.time(); A, n = reduce(p, a, (W0, H0), Q, off=of, flex=flex, **V[nm]); S, c, sv = solve(A, m); Z.append(np.diag(S)); e = err(S, R); say(nm, of, 'q', qq, 'pts', len(p.X), 'n', n, 'rank', int((sv > 1e-11*sv[0]).sum()), 'cond %.1e' % (sv[0]/sv[-1]), 'err', *e, 't %.0f' % (time.time()-t0))
        if kind == 'shift': Z = np.array(Z); say('SPREAD', nm, [round(float(100*z), 2) for z in np.ptp(Z, 0)/Z.mean(0)])
if __name__ == '__main__': main(*sys.argv[1:])
