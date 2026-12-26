"""one step place, each change switched off in turn: python at.py SCENE H PLACE MOVE"""
import sys, numpy as np, scenes, vform, t1
n, h, s, m = sys.argv[1], *map(float, sys.argv[2:5])
for o in (dict(), dict(edge=0), dict(edge=2), dict(mean=0), dict(cut=0), dict(edge=0, cut=0, mean=0), dict(nt=9), dict(diff=0)):
    vform.OPT.update(edge=1, cut=1, mean=1, nt=6, diff=1.); vform.OPT.update(o); F = vform.Form(); y = t1.asker(F, scenes.MOVE[n], h, 1e4); a, b = y(s), y(s+m); p = F.po.sp[0]
    print(n, h, o, 'energy %.1e' % np.abs(b[0]/a[0]-1).max(), 'flow', ' '.join('%.1e' % z for z in np.sqrt(((b[1]-a[1])**2).sum((1, 2))/(a[1]**2).sum((1, 2)))), 'pieces', p.np, 'unknowns', p.info['unknowns'], 'rows', p.info['rows'], flush=True)
