"""one.py OUT CASE FORM key=value ...: one solve alone in its process. FORM today: L beta top; second: h n beta reach bits sub again; none, warm: only loading."""
import sys, json, time, resource, os
fn, case, form = sys.argv[1:4]; a = dict(q.split('=', 1) for q in sys.argv[4:]); hw = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; now = lambda: int(open('/proc/self/statm').read().split()[1]) * 4096
from cases_x import CASES
sc = dict(CASES[case]) if case in CASES else {}; mv = [float(x) for x in a.get('move', '0,0,0').split(',')]
if 'org' in a: sc['org'] = [float(x) for x in a['org'].split(',')]
if 'gap' in a: sc['gap'] = float(a['gap'])
if form in ('today', 'none'):
    import tod; base = now(); b2 = hw()
    if form == 'today': o = tod.solve(dict(sc, move=mv), int(a['L']), float(a.get('beta', .5)), int(a.get('top', 1)))
    else: o = {}
else:
    import numpy as np, geo, mix; q = mix.Room(geo.plate(.5), 4., (0., 0., 0.), log=lambda *x, **k: None, n=2); q.setup(least=8, bits=int(a.get('bits', 32))); q.solve(2, log=lambda *x, **k: None); del q; base = now(); b2 = hw(); o = {}
    if form == 'second':
        h = float(a.get('h', 1)); n = int(a.get('n', 7)); s = geo.plate(sc['gap'], sc['tilt'], sc['at'], sc['half']); turned = s.kind == 'turned'; be = float(a.get('beta', 2 if turned else 3)); org = np.array(sc['org']) * h if 'org' not in a else np.array(sc['org']); org = org - np.array(mv); org = org - h * np.ceil(org / h - 1e-12) if h != 1 else org; c0 = time.process_time()
        R = mix.Room(s, h, org, 0, float(a.get('reach', 1.25)), 2, n, be, log=lambda *x, **k: None); pa = hw(); R.setup(int(a.get('bits', 32))); c1 = time.process_time(); ps = hw(); F = R.solve(int(a.get('most', 60)), log=lambda *x, **k: None); c2 = time.process_time(); pk = hw()
        o = dict(R=F.tolist(), cells=len(R.lv0.cells), rich=sum(any(k) for k in R.lv0.keys), unknowns=R.lv0.N, points=R.np, vol=R.vol, wet=512 - 8 * float(np.prod(sc['half'])), store=R.store(), steps=R.steps, ran=R.ran, last=R.last, t=dict(set_up=c1 - c0, solve=c2 - c1, fields=R.tf, products=R.th, assembly=R.t_asm), peak_asm=pa, peak_set=ps, peak_solve=pk, again={}, sub={}); x = R.x
        for q in filter(None, a.get('again', '').split(',')): o['again'][q] = R.again(x, int(q)).tolist()
        for q in filter(None, a.get('sub', '').split(',')): C = R.sub(int(q)); R.setup(32, lv0=C); o['sub'][q] = R.solve(60, log=lambda *x, **k: None).tolist()
o.update(case=case, form=form, args=a, base=base, base_high=b2, high=hw()); json.dump(o, open(fn, 'w'))
