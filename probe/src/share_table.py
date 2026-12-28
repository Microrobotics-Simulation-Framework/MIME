"""python share_table.py OUT scene ...   scenes: dfloor discs floor boxes. Three share rules, five gaps, whole and half cells, sums on fitted triangles (so points play no part)."""
import sys, os
os.environ['RULES'] = 'p,H,F'
import subprocess
for k in sys.argv[2:]: subprocess.run([sys.executable, 'film.py', sys.argv[1]]+['%s:%s:1e6' % (k, g) for g in ('.3', '.1', '.03', '.01', '.003')], check=True)
