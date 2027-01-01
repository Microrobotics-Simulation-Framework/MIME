"""many.py H "FILE:NAME,..." "POINTS" "STEPS" "RULES" [more]: marches one after another through run.py, one json and its wall time each"""
import sys, subprocess, time, json, resource, os
import run, march, soft, free, batch                # (so that they are sent along)
H, S, P, D, R = sys.argv[1:6]; more = sys.argv[6:]; tag = os.environ.get('TAG', '')
for s in S.split(','):
    for p in P.split():
        for d in D.split():
            for r in R.split():
                f, n = s.split(':'); o = 'out_%s__%s__%s__%s__%s%s.json' % (n, p, d, r, H, tag); t = time.time(); print('=== '+o, flush=True); e = subprocess.call([sys.executable, 'run.py', s, '--point', p, '--dt', d]+([] if r == 'plain' else ['--rule', r])+['--H', H, '--out', o]+more); w = time.time()-t; print('=== exit %d wall %.0f s peak %.2f GB' % (e, w, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/2**20), flush=True)
                json.dump(dict(exit=e, wall=w), open(o.replace('out_', 'wall_', 1), 'w'))
