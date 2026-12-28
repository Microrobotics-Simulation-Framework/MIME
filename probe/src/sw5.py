"""sw3.py with more rows: E.. = the same row with other end shares; N = the two-solve rule"""
import sw3, tri, tri5, scenes, leanb, pull, sys, runpy, os, itertools, subprocess
R = dict(X='B.05,M.45,M.45,B.05', F='M.75,B.25', E02='B.02,M.48,M.48,B.02', E10='B.1,M.4,M.4,B.1')
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); k = [(z.split('=')[0], z.split('=')[1].split(':' if z[:2] == 'r=' else ',')) for z in sys.argv[1:]]; J = []; from concurrent.futures import ThreadPoolExecutor as T
    for v in itertools.product(*[b for _, b in k]):
        d = dict(zip([x for x, _ in k], v)); r = d.pop('r').split('@'); d['p'] = R[r[0]]; d['dt'] = r[1]; pr = d.pop('prog', 'tri5.py')
        if 'T' not in d: q = float(d['dt']); d['T'] = '%g' % (int(float(scenes.scene(d['scene'], 1)['T'])/q+1e-6)*q)
        J.append(['timeout', '7000', sys.executable, pr, 'out/%s.json' % '_'.join([d['scene'], r[0]]+[x+y.replace(',', '') for x, y in d.items() if x not in ('scene', 'p')])]+[x+'='+y for x, y in d.items()])
    def go(c): r = subprocess.run(c, capture_output=True, text=True); print(' '.join(c[4:]), '\n', r.stdout[-700:], r.stderr[-600:], flush=True)
    with T(4) as p: list(p.map(go, J))
