"""arms: rest | dense | shift | dig. Prints one line a variant."""
import sys, time, numpy as np, mscene as ms, mref
from skin import *
def say(*a): print(*a, flush=True)
V = {'mixG': dict(share=2, cop=2, layers=(.5, .125, .03125, .0078125)), 'mixL': dict(share=2, cop=3, layers=(.5, .125, .03125, .0078125)), 'mixG2': dict(share=2, cop=2, layers=(.5, .125)),
     'shl_h2': dict(share=2, layers=(.5, .125), h=.5), 'shl3': dict(share=2, layers=(.5, .125, .03125)), 'shcl2': dict(share=2, cop=1, layers=(.5, .125)),
     'shl4': dict(share=2, layers=(.5, .125, .03125, .0078125)), 'shcl4': dict(share=2, cop=1, layers=(.5, .125, .03125, .0078125)), 'shl4_h2': dict(share=2, layers=(.5, .125, .03125, .0078125), h=.5), 'coplad2lay4': None,
     'sh1': dict(share=1), 'sh1_h2': dict(share=1, h=.5), 'sh2': dict(share=2), 'shc': dict(share=2, cop=1), 'shl': dict(share=2, layers=(.5, .125)), 'shcl1': dict(share=2, cop=1, layers=(.5,)), 'lean': dict(share=2, cop=1, layers=(.5, .125)), 'lean3': dict(share=2, cop=1, layers=(.5, .125, .0625)), 'shc_h2': dict(share=2, cop=1, h=.5),
     'one': {}, 'lad2': dict(lad=2), 'lad3': dict(lad=3), 'lad4': dict(lad=4), 'beta': dict(beta=.5), 'one_h2': dict(h=.5), 'lad2_h2': dict(h=.5, lad=2), 'one_h4': dict(h=.25), 'cop': dict(cop=1), 'coplad2': dict(cop=1, lad=2), 'cap.5': dict(cap=.5), 'cap2': dict(cap=2.), 'cap.5_h2': dict(cap=.5, h=.5), 'cap.25_h4': dict(cap=.25, h=.25), 'lad3_h2': dict(h=.5, lad=3), 'coplad3': dict(cop=1, lad=3), 'coplad2_h2': dict(cop=1, lad=2, h=.5), 'face': dict(face=1),
     'lay2': dict(layers=(.5, .125)), 'lay3': dict(layers=(.5, .125, .03125)), 'lay4': dict(layers=(.5, .125, .03125, .0078125)), 'coplay3': dict(layers=(.5, .125, .03125), cop=1), 'coplay4': dict(layers=(.5, .125, .03125, .0078125), cop=1), 'lay3_h2': dict(layers=(.5, .125, .03125), h=.5)}
def path(l, t, a, names, q=1.2, room=(6., 4.5), n=12):
    """a box lowered from gap .30 to .08 in steps of .02 over a lattice that stays: force against the mesh, change of the ratio between neighbours"""
    Z = {}; W0, H0 = room; a = float(a); q = float(q)
    for i in range(n):
        sc = scene(float(l), float(t), .30-.02*i, 0., W0, H0, a); Q = np.array(sc['bodies'][0]['poly']); R = np.diag(truth(sc, q, 3, a)); p = Pts(sc, q)
        for nm in names.split(','): A, _ = reduce(p, a, room, Q, off=(.37, .21), **V[nm]); S, _, _ = solve(A, 3); Z.setdefault(nm, []).append(np.diag(S)/R); say(i, nm, (100*(Z[nm][-1]-1)).round(2))
    for nm, z in Z.items(): z = np.array(z); say('PATH', nm, 'worst err %', (100*abs(z-1).max(0)).round(2), 'worst change a step', (100*abs(np.diff(z, axis=0)).max(0)).round(2), 'worst second difference', (100*abs(np.diff(z, 2, axis=0)).max(0)).round(2))
def march(l, t, gap, rho, names, q=1.2, n=12, step=.1, room=(6., 4.5)):
    """told speed 1 along x from rest, implicit steps, old flow read at the place (not carried) in both; force along x and torque"""
    W0, H0 = room; n = int(n); a = float(rho)/step; q = float(q); old = None; Fr = []; S_ = {nm: [] for nm in names.split(',')}; prev = {nm: None for nm in S_}
    for i in range(n):
        sc = scene(float(l), float(t), float(gap), 0., W0, H0, a, x=2.2+step*(i+1)); Q = np.array(sc['bodies'][0]['poly']); r = mref.Ref(dict(sc, given=[[1., 0., 0.]], loads=[]), q, None if old is None else (lambda X, o=old: o.flow(X)[-1])); old = r; Fr.append(r.F[0].copy()); p = Pts(sc, q)
        for nm in S_:
            vo = np.zeros((len(p.X), 2))
            if prev[nm] is not None:
                Qo, c = prev[nm]; inn = ms.inpoly(p.X, Qo) | (ms.segd(p.X, Qo) < 1e-9); vo[inn] = [1., 0.]; ix = np.flatnonzero(~inn)
                for j in range(0, len(ix), 9000): k = ix[j:j+9000]; s = Skin(p.X[k], room, Qo, box=prev[nm+'_box'], **V[nm]); vo[k] = s.u(np.r_[c, [1., 0., 0.]])
            A, m_ = reduce(p, a, room, Q, vo=vo, **V[nm]); A = np.c_[A[:, :m_+3], -A[:, -1]]; S, c, sv = solve(A, 4); cc = c[:, 0]+c[:, 3]; prev[nm] = (Q, cc); prev[nm+'_box'] = p.X; F = S[:3, 0]+S[:3, 3]; S_[nm].append(F); say(i, nm, 'force', F.round(2), 'mesh', Fr[-1].round(2), 'off %', round(100*(F[0]/Fr[-1][0]-1), 2))
    Fr = np.array(Fr)
    for nm, F in S_.items(): F = np.array(F); z = F[:, 0]/Fr[:, 0]; say('MARCH', nm, 'worst off % after step 1', round(100*abs(z[1:]-1).max(), 2), 'worst change of ratio a step', round(100*abs(np.diff(z[1:])).max(), 2), 'torque off / largest force x', (100*abs(F[1:, 2]-Fr[1:, 2]).max()/abs(Fr[1:, 0]).max()).round(2))
def main(kind, l, t, gap, ang, a, names, q=.6, W0=6., H0=4.5):
    gap = None if gap == 'none' else float(gap); a = float(a); q = float(q); sc = scene(float(l), float(t), gap, float(ang), W0, H0, a); Q = np.array(sc['bodies'][0]['poly']); flex = int(float(t) > 0 and float(l)/float(t) > 5 and float(ang) == 0); m = 5 if flex else 3
    R = [truth(sc, z, m, a) for z in (1.5*q, q)]; say('scene', l, t, gap, ang, 'a', a, 'truth own', err(*R), 'diag', [float('%.5g' % z) for z in np.diag(R[1])]); R = R[1]
    for nm in names.split(','):
        nm, *o = nm.split('@'); off = [(.37, .21)] if kind != 'shift' else [(.37, .21), (.37+1/6, .21), (.7, .4), (.05, .9), (.87, .6), (.2, .55)]; Z = []
        for of in off:
            for qq in ((q, ) if kind == 'shift' else (1.5*q, q)):
                p = Pts(sc, qq); t0 = time.time(); A, n = reduce(p, a, (W0, H0), Q, off=of, flex=flex, **V[nm]); S, c, sv = solve(A, m); Z.append(np.diag(S)); e = err(S, R); say(nm, of, 'q', qq, 'pts', len(p.X), 'n', n, 'rank', int((sv > 1e-11*sv[0]).sum()), 'cond %.1e' % (sv[0]/sv[-1]), 'err', *e, 't %.0f' % (time.time()-t0))
        if kind == 'shift': Z = np.array(Z); say('SPREAD', nm, [round(float(100*z), 2) for z in np.ptp(Z, 0)/Z.mean(0)])
if __name__ == '__main__': dict(path=path, march=march).get(sys.argv[1], main)(*sys.argv[1+(sys.argv[1] in ('path', 'march')):])
