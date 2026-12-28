"""python fsw.py scene=a,b rho=1,2 dt=.05,.025 : the frozen rule, several runs, one file each"""
import sys, frul
kw = dict(z.split('=', 1) for z in sys.argv[1:])
for s in kw['scene'].split(','):
    for r in kw['rho'].split(','):
        for d in kw['dt'].split(','): print('==', s, r, d, flush=True); frul.HOOK.clear(); frul.run('f_%s_%s_%s' % (s, r, d), dict(scene=s, rho=r, dt=d))
