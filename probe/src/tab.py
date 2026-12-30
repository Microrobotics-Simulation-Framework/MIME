"""tab.py 'opts;opts' SCENE...: the judge, once per set of options"""
import sys, subprocess
for o in sys.argv[1].split(';'): subprocess.run([sys.executable, 'score8.py', 'form.py', *['scenes/%s.json' % s for s in sys.argv[2:]], *o.split(','), 'out=out.txt'])
