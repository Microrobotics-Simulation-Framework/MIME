"""python sc.py scene,scene,... [key=value ...]: my form under the test seat's judge, one short line each (local or runner)"""
import sys, os, json, time, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H+'/pub', H+'/../r8tst/pub', H]
import importlib; import score8; from scene8 import Scene
form = importlib.import_module(os.environ.get('FORM', 'form_lab')); D = os.environ.get('DIR') or os.path.dirname(os.path.abspath(score8.__file__)); o = dict(v.split('=', 1) for v in sys.argv[2:]); out = o.pop('out', None); cells = [float(v) for v in o.pop('cell', '1').split('/')]; k0 = {k: float(v) for k, v in o.items()}
for n in sys.argv[1].split(','):
    for c in cells:
        S = Scene(D+'/scenes/%s.json' % n); t = time.time()
        try: r = form.solve(S, c, **k0); f = r['form']; z, own = score8.refer(S, D+'/refs'); q = score8.compare(S, r['P'], z['P']); A = np.array([b.area for b in S.bodies]); bad = max(abs(f.area[1:1+len(A)]/A-1).max(), abs(f.area[0]/(np.prod(S.room)-A.sum())-1)); d = dict(scene=n, cell=c, opt=k0, verdict=score8.verdict(q, own, c), **q, own=[own['worst'], own['worst_mix']], n=r['n'], pts=r['pts'], area=bad*100, res=f.res, steps=f.steps, warn=r['warn'], sec=round(time.time()-t, 1), close=score8.ratio(score8.closing(S, r['at']), z))
        except Exception as e: import traceback; traceback.print_exc(); d = dict(scene=n, cell=c, opt=k0, verdict='FAILED', failed=repr(e))
        print('%-13s %-4g %-10s single %7.2f mix %7.2f %7.2f own %.2f/%.2f n %4d pts %6d area %.4f res %.0e it %d %5.1fs %s' % (n, c, d['verdict'], d['worst'], *d['mix'], *d['own'], d['n'], d['pts'], d['area'], d['res'], d['steps'], d['sec'], ('hold %s ' % d['hold'] if 'hold' in d else '')+' '.join('%s %.1f' % v for v in d['single'].items())[:110]) if 'worst' in d else d, flush=True)
        if 'worst' in d and r['warn']: print('   warn', r['warn'], flush=True)
        if out: open(out, 'a').write(json.dumps(d)+'\n')
