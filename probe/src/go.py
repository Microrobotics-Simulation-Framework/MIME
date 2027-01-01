"""go.py "SCENE:POINT:STEP:LEVEL" ...: companions of entrant new"""
import sys, subprocess, os
import run11, scene11, new, newsoft, step, count
os.makedirs('out', exist_ok=True)
for a in sys.argv[1:]:
    n, P, h, l = a.split(':'); print('===', a, flush=True); e = subprocess.call([sys.executable, 'run11.py', n, P, h, 'out/%s.json' % a.replace(':', '_'), 'who=new', 'prog=new', 'soft=newsoft', 'limit=25', 'level='+l]); print('=== exit', e, flush=True)
