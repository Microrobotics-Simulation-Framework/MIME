"""ladder.py: one ball and one box (sides 1 : .85 : .75, turned .5 about (1,2,3)) at growing sizes, middle of the room but off its lines; cells of 1. For: the smallest body that passes"""
import numpy as np
from gen3s import rotm, scene, save, cross, E, Z
c = [3.93, 3.08, 2.91]
for w in (.3, .45, .6):
    for k in ('ball', 'box'):
        h = w/2; H = [h, .85*h, .75*h]; b = dict(name='body', ratio='rigid', c=c, rho=0., shape=k); V = 4/3*np.pi*h**3 if k == 'ball' else float(8*np.prod(H)); b.update(dict(R=h) if k == 'ball' else dict(half=H, Q=rotm((1, 2, 3), .5).tolist()))
        L = [dict(name='push_'+v, parts=[dict(on='body', f0=(E[i]/V).tolist(), A=Z, c=c)]) for i, v in enumerate('xyz')]+[dict(name='turn_'+v, parts=[dict(on='body', f0=[0.]*3, A=(np.array(cross(E[i]))/V).tolist(), c=c)]) for i, v in enumerate('xyz')]
        save(scene('l%s-%g' % (k, w), 'small', [b], L, 0.))
