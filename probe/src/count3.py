"""python count3.py 'dict of options' cells SCENE ...: numbers of a form, no points"""
import sys, time; from form3 import *; from scene3 import Scene3
for f in sys.argv[3:]:
    for h in eval(sys.argv[2]):
        S = Scene3('scenes3/%s.json' % f); t = time.time(); q = Form3(S.bodies, S.room, S.al, h=h, **eval(sys.argv[1])); print('%-24s cell %.2f' % (f, h), q.N, 'GiB %.2f' % (q.N**2*8/2**30), q.parts, 'edge numbers by level', [[int((l[3][:l[4][3]] >= 0).sum()) for l in g['S'].lev] for g in q.G], '%.1f s' % (time.time()-t), flush=True)
