"""python pool.py N 'key=v key=v' ... : several runs of wrn.py side by side, N at once, one thread each"""
import sys, subprocess, os, time
from concurrent.futures import ThreadPoolExecutor as T
import wrn, shp  # sent along
os.makedirs('out', exist_ok=True); t0 = time.time()
def go(j):
    k = dict(z.split('=', 1) for z in j.split()); n = '%s_%s_%s' % (k['scene'].replace('.', ''), k['rho'], k.pop('tag', k.get('dt', '.05')[1:])+'_m'); e = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
    r = subprocess.run([sys.executable, 'wrn.py', 'out/'+n+'.json']+['%s=%s' % z for z in k.items()], capture_output=True, text=True, env=e); print(n, 'code', r.returncode, 'at', round(time.time()-t0), '\n', r.stdout[-900:], r.stderr[-500:], flush=True); return r.returncode
if __name__ == '__main__':
    with T(int(sys.argv[1])) as p: sys.exit(max(p.map(go, sys.argv[2:])))
