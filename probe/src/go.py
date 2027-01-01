"""go.py "SCENE:POINT:STEP:LEVEL[:option=value,...]" ...: one run after another through run11.py; output out/NAME.json"""
import sys, subprocess, os, json
import run11, scene11, plain, soft, step, count, film, outline
os.makedirs('out', exist_ok=True); F = json.load(open('sis.json'))
for a in sys.argv[1:]:
    n, P, h, l, *o = a.split(':'); o = o[0].split(',') if o else []; f = ['scenes=sis.json'] if n in F else []; name = '_'.join([n, P, h, l]+[z.replace('=', '') for z in o])
    print('===', name, flush=True); e = subprocess.call([sys.executable, 'run11.py', n, P, h, 'out/%s.json' % name, 'prog=plain', 'limit=50', 'level='+l]+f+o); print('=== exit', e, flush=True)
