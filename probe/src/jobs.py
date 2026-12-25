import numpy as np
POSES = [(.13, (.21, .37, .3)), (-.41, (.702832, .617203, .846583)), (.67, (.058086, .341849, 1.074967))]
J = lambda tag, n, x=.13, mode='each', seed=1, pose=(.21, .37, .3), free=0, **kw: dict(tag=tag, n=n, x=x, mode=mode, seed=seed, pose=list(pose), free=free, kw={**dict(rho=6.4, K_max=14), **kw})
def tiny(): return [J('t', 0), J('t', 1, scale=4.), J('t', 1), J('t', 2, scale=4.)]
def small(): return [J('fix', 10, scale=4.)]
def big(): return [J('fix', n, x, 'each', s, p) for n, k in ((40, 1), (20, 2), (10, 2)) for s, (x, p) in list(zip((1, 2, 3), POSES))[:k]]          # the rule itself
def fixed(): return [J('fix', n, x, m, s, p, scale=q) for q in (2., 4., 8.) for n in (40, 20, 10) for m in ('each', 'one') for s, (x, p) in zip((1, 2, 3), POSES)]
def blind(): return [J('blind', n, x, 'blind', s, p, h=h, scale=max(2 * h, .5), K_max=14) for h in (1., .5, .25, .125) for n in (40, 20, 10) for s, (x, p) in zip((1, 2, 3), POSES)]
def capped(): return [J('cap', n, x, 'each', s, p, K_max=k, scale=2.) for k in (0, 1, 2, 3, 4, 5, 6) for n in (40, 10) for s, (x, p) in zip((1, 2, 3), POSES)]
def free(): return [J('free', n, .13, 'each', 1, POSES[0][1], 1, scale=q) for q in (8., 4.) for n in (5, 10, 20, 40)]
XS = np.linspace(-.3, .3, 121)
def path(): return [J('path', 20, float(x), 'each', 2, POSES[1][1], scale=q) for q in (4., 2.) for x in XS]
def sq(): return [dict(J('sq', 6, float(-.4 * np.cos(np.pi * k / 20)), 'each', 3, scale=q), sq=1) for q in (4., 1.) for k in (4, 8, 12, 16, 20)]
SETS = dict(sq=sq, tiny=tiny, small=small, big=big, fixed=fixed, blind=blind, capped=capped, free=free, path=path)
if __name__ == '__main__': print({k: len(v()) for k, v in SETS.items()})
