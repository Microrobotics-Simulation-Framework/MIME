"""several runs of rul.py side by side: python sw.py key=v,v2 key=v ...  (all combinations; ':' stands for ',' inside a value); 4 at once"""
import sys, itertools, subprocess, os
from concurrent.futures import ThreadPoolExecutor as T
import rul, scenes  # sent along
os.makedirs('out', exist_ok=True)
if __name__ == '__main__':
    k = [(z.split('=')[0], z.split('=')[1].split(',')) for z in sys.argv[1:]]; J = []
    for v in itertools.product(*[b for _, b in k]):
        d = dict(zip([a for a, _ in k], v)); r = d.pop('r', None)
        if r: d.update(dict(S=dict(rule='S'), R=dict(rule='R'), D=dict(rule='D')).get(r) or dict(rule='E', e=r))
        n = '_'.join([d.get('scene', 'str')]+([r] if r else [])+[a+b.replace(':', '') for a, b in d.items() if a not in ('scene', 'rule', 'e')]); J.append(['timeout', '10000', sys.executable, 'rul.py', 'out/'+n+'.json']+[a+'='+b.replace(':', ',') for a, b in d.items()])
    def go(c): r = subprocess.run(c, capture_output=True, text=True, env=dict(os.environ, **{k: '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS', 'OPENBLAS_NUM_THREADS')})); print(' '.join(c[4:]), '\n', r.stdout[-700:], r.stderr[-600:], flush=True)
    with T(4) as p: list(p.map(go, J))
