"""python pl.py PROG 'a=1 b=2 / a=1 b=3' : runs of PROG side by side, 4 at once; output out/<values joined>.EXT (third argument, npz if none)"""
import sys, subprocess
from concurrent.futures import ThreadPoolExecutor as T
def go(j): n = '_'.join(z.split('=')[0][:2]+z.split('=')[1].replace(',', '') if i else z.split('=')[1] for i, z in enumerate(j.split())); e = sys.argv[3] if len(sys.argv) > 3 else 'npz'; r = subprocess.run([sys.executable, sys.argv[1], 'out/%s.%s' % (n, e)]+j.split(), capture_output=True, text=True); print('==', j, r.returncode, '\n', r.stdout[-1500:], r.stderr[-700:], flush=True)
if __name__ == '__main__':
    with T(4) as p: list(p.map(go, [j.strip() for j in sys.argv[2].split('/') if j.strip()]))
