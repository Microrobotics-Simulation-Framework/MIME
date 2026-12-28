"""several runs of mid.py side by side: python swm.py key=v,v2 key=v ... (all combinations; ':' stands for ',' inside a value); 4 at once"""
import sys, itertools, subprocess, os
from concurrent.futures import ThreadPoolExecutor as T
import mid, scenes, carry
os.makedirs('out', exist_ok=True)
if __name__ == '__main__':
    k = [(z.split('=')[0], z.split('=')[1].split(',')) for z in sys.argv[1:]]; J = []
    for v in itertools.product(*[b for _, b in k]):
        d = dict(zip([a for a, _ in k], v)); n = '_'.join([d['scene'], 'mid']+[a+b.replace(':', '') for a, b in d.items() if a != 'scene']); J.append(['timeout', '5400', sys.executable, 'mid.py', 'out/'+n+'.json']+[a+'='+b.replace(':', ',') for a, b in d.items()])
    def go(c): r = subprocess.run(c, capture_output=True, text=True); print(' '.join(c[4:]), '\n', r.stdout[-500:], r.stderr[-500:], flush=True)
    with T(4) as p: list(p.map(go, J))
