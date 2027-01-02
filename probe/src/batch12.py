"""batch12.py "SCENE POINT STEP [key=value ...]; SCENE ...": runs one after another through run12.py, one json each"""
import sys, subprocess, run12                     # (so that it is sent along)
for z in sys.argv[1].split(';'):
    w = z.split(); n = '_'.join(w).replace('=', ''); print('=== '+n, flush=True); e = subprocess.call([sys.executable, 'run12.py', *w[:3], 'out_%s.json' % n, *w[3:]]); print('=== exit %d' % e, flush=True)
