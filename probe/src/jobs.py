"""the jobs. RULE: the placement rule's levels at rho 6.4, no cap reached. SEED written before any run."""
import numpy as np
SEED = 7302641; GAPS = (.1, .01, 1e-3, 1e-4, 1e-5, 1e-6); RULE = dict(rho=6.4, K_max=14); ARMS = ('W', 'P', 'K')
LEAF = {.1: 2. ** -3, .01: 2. ** -5, 1e-3: 2. ** -7, 1e-4: 2. ** -8, 1e-5: 2. ** -10, 1e-6: 2. ** -12}     # leaf at the throat under the rule
OLD = [(.702832, .617203, .846583), (.058086, .341849, 1.074967), (.302754, .002261, 1.423805), (.44185, .059744, .801279), (.095978, .784246, .428891), (.477939, .452098, .687195), (.199384, .366122, 1.36011), (.147065, .4184, .361681)]
GEN = [(.21, .37, 0.), (.21, .37, .5), OLD[0], OLD[1], OLD[2]]
J = lambda tag, kind, g, p, arm, **kw: dict(tag=tag, kind=kind, gap=g, pose=[float(z) for z in p], arm=arm, kw={**RULE, **kw})
def fresh(): r = np.random.default_rng(SEED).random((len(GAPS), 20, 3)); return {g: [(a, b, c * np.pi / 2) for a, b, c in r[i]] for i, g in enumerate(GAPS)}
def control():
    c = [(.01, GEN[0]), (1e-3, GEN[1]), (1e-4, GEN[0]), (1e-3, OLD[3]), (1e-4, OLD[3]), (1e-3, (.21, .0005, 0.)), (1e-4, (.21, .00005, 0.))]
    return [J('ctl', 'cyl', g, p, a) for g, p in c for a in ('P', 'W')]
def bridge(): return [dict(j, arm=a, tag='brg') for j in control()[::2] for a in ('K', 'N')]
def generic(): return [J('gen', 'cyl', g, p, a) for g in GAPS for p in GEN for a in ARMS]
def old(): return [J('old', 'cyl', g, p, a) for g in GAPS for p in OLD[3:] for a in ARMS]
def new(): F = fresh(); return [J('new', 'cyl', g, p, a) for k in range(20) for g in GAPS for p in F[g][k:k + 1] for a in ARMS]
def line():
    o = []
    for g in GAPS:
        for base, y in (('mid', g / 2), ('wall', 0.), ('body', g)):
            for e in (0., 1e-9, -1e-9, 1e-6, -1e-6, 1e-3, -1e-3):
                for a in ARMS: o.append(dict(J('line', 'cyl', g, (.21, y + e * LEAF[g], 0.), a), base=base, off=e))
    return o
def edge():
    return [dict(J('edge', 'cyl', g, (.21, -e * LEAF[g], 0.), 'W'), base='wall', off=-e, pad=p) for g in (.01, 1e-3, 1e-4) for e, p in ((1e-6, 1), (1e-3, 1), (.1, 0), (.5, 0), (1., 0), (2., 0))]
def flat(): return [J('flat', 'flat', g, (x, y, t), a) for g in (.01, 1e-3) for t in (0., .1, .5) for x, y in ((.21, .37), (.702832, .617203), (.058086, .341849), (.477939, .784246)) for a in ARMS]
def resolved():
    k = dict(kappa=1e12, gamma=4., lu=0); return [J('ref', 'cyl', .1, GEN[0], 'W', **k), J('ref', 'cyl', .1, GEN[1], 'W', **k), J('ref', 'cyl', .01, GEN[0], 'W', **k), J('ref', 'cyl', .01, GEN[1], 'W', **k), J('ref', 'cyl', 1e-3, GEN[0], 'W', kappa=1e12, gamma=2., lu=0), J('ref', 'cyl', 1e-3, GEN[1], 'W', kappa=1e12, gamma=2., lu=0), J('ref', 'flat', .01, GEN[0], 'W', kappa=1e12, gamma=1., lu=0), J('ref', 'flat', .01, GEN[1], 'W', kappa=1e12, gamma=1., lu=0)]
SETS = dict(edge=edge, bridge=bridge, control=control, generic=generic, old=old, new=new, line=line, flat=flat, resolved=resolved)
if __name__ == '__main__': print({k: len(v()) for k, v in SETS.items()})
