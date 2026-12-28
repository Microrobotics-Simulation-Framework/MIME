"""several runs side by side: python sw3.py scene=a,b rho=1,10 dt=.05,.075 r=F:P   r = rules; r=F@.05:P@.075 ties a step to a rule. 4 at once"""
import sys, itertools, subprocess, os
from concurrent.futures import ThreadPoolExecutor as T
import tri, scenes, leanb, pull  # sent along
R = dict(X='B.05,M.45,M.45,B.05', Y='B.1,M.8,B.1', F='M.75,B.25', P='M.45,M.45,B.1', Q='M.6,M.3,B.1', S='M.3,M.6,B.1')
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); k = [(z.split('=')[0], z.split('=')[1].split(':' if z[:2] == 'r=' else ',')) for z in sys.argv[1:]]; J = []
    for v in itertools.product(*[b for _, b in k]):
        d = dict(zip([x for x, _ in k], v)); r = d.pop('r').split('@'); d['p'] = R[r[0]]
        if len(r) > 1: d['dt'] = r[1]
        if 'T' not in d: q = float(d.get('dt', .05)); d['T'] = '%g' % (int(float(scenes.scene(d['scene'], 1)['T'])/q+1e-6)*q)
        J.append(['timeout', '3000', sys.executable, 'tri.py', 'out/%s.json' % '_'.join([d['scene'], r[0]]+[x+y.replace(',', '') for x, y in d.items() if x not in ('scene', 'p')])]+[x+'='+y for x, y in d.items()])
    def go(c): r = subprocess.run(c, capture_output=True, text=True); print(' '.join(c[4:]), '\n', r.stdout[-500:], r.stderr[-600:], flush=True)
    with T(4) as p: list(p.map(go, J))
