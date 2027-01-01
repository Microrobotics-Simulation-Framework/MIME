"""go.py "SCENE:POINT:STEP:LEVEL" ...: companions of entrant rad"""
import sys, subprocess, os
import run11, scene11, rad, rsoft, step, count
os.makedirs('out', exist_ok=True)
for a in sys.argv[1:]:
    n, P, h, l = a.split(':'); print('===', a, flush=True); e = subprocess.call([sys.executable, 'run11.py', n, P, h, 'out/%s.json' % a.replace(':', '_'), 'who=rad', 'prog=rad', 'soft=rsoft', 'limit=25', 'level='+l]); print('=== exit', e, flush=True)
