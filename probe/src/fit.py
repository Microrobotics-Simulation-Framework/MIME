"""fitted box code (r6ate's box.py) for scenes lea, str, sud: python fit.py scene rho"""
import subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor as T
sc, rho = sys.argv[1:3]; os.makedirs('out', exist_ok=True); x0 = '.85' if sc == 'lea' else '1.6'
def go(f): k = dict(d0='.0005', nl='90', nt='100', nyb='44', nyt='76', dt='.0025') if f else dict(d0='.001', nl='60', nt='70', nyb='30', nyt='50', dt='.005'); r = subprocess.run([sys.executable, 'box.py', 'out/fit_%s_%s_%d.json' % (sc, rho, f), 'rho='+rho, 'x0='+x0, 'T=.6', 'start='+('rest' if sc == 'sud' else 'slow')]+['%s=%s' % z for z in k.items()], capture_output=True, text=True); print(r.stdout[-900:], r.stderr[-500:], flush=True)
with T(2) as p: list(p.map(go, (0, 1)))
