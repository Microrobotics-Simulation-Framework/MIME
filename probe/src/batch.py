"""batch.py "SCENES" "POINTS" "STEPS" "RULES" H [more]: marches one after another through run.py, one json each"""
import sys, subprocess
import run, march, soft, free                      # (so that they are sent along)
S, P, D, R, H = sys.argv[1:6]
for s in S.split():
    for p in P.split():
        for d in D.split():
            for r in R.split(): n = '%s_%s_%s_%s_%s' % (s, p, d, r, H); print('=== '+n, flush=True); e = subprocess.call([sys.executable, 'run.py', 'open_scenes.json:'+s, '--point', p, '--dt', d, '--rule', r, '--H', H, '--out', 'out_%s.json' % n]+sys.argv[6:]); print('=== exit %d' % e, flush=True)
