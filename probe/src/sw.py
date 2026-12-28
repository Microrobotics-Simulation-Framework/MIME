"""several runs of rul.py side by side: python sw.py key=v,v2 key=v ...  (all combinations; ':' stands for ',' inside a value); 4 at once"""
import sys, itertools, subprocess, os
from concurrent.futures import ThreadPoolExecutor as T
V = dict(old={}, near=dict(gs='2', reach='1.5'), one=dict(gs='3', ct='2'), short=dict(gs='3', ct='2', nat='0'), plain=dict(gs='2', ct='2', nat='0'), nat0=dict(nat='0'))
import rul, scenes  # sent along
os.makedirs('out', exist_ok=True)
JOBS = 2 if 'h=.5' in sys.argv else 4      # half cells need about 3 GB each
if __name__ == '__main__':
    k = [(z.split('=')[0], z.split('=')[1].split(',')) for z in sys.argv[1:]]; J = []
    for v in itertools.product(*[b for _, b in k]):
        d = dict(zip([a for a, _ in k], v)); r = d.pop('r', None); d.update(V[d.pop('v')] if 'v' in d else {})
        if r: d.update(dict(S=dict(rule='S'), R=dict(rule='R'), D=dict(rule='D')).get(r) or dict(rule='E', e=r))
        n = '_'.join([d.get('scene', 'str')]+([r] if r else [])+[a+b.replace(':', '') for a, b in d.items() if a not in ('scene', 'rule', 'e')]); J.append(['timeout', '2700', sys.executable, 'rul.py', 'out/'+n+'.json']+[a+'='+b.replace(':', ',') for a, b in d.items()])
    def go(c): r = subprocess.run(c, capture_output=True, text=True); print(' '.join(c[4:]), '\n', r.stdout[-700:], r.stderr[-600:], flush=True)
    with T(JOBS) as p: list(p.map(go, J))
