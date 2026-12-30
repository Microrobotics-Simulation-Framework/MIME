"""warn.py scene,... [key=val]: the number of est.py beside the true miss"""
import sys, os, json, time, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H+'/pub', H+'/../r8tst/pub', H]
import importlib; import score8, est; from scene8 import Scene
F = importlib.import_module(os.environ.get('FORM', 'form_lab')); D = os.environ.get('DIR') or os.path.dirname(os.path.abspath(score8.__file__)); o = dict(v.split('=', 1) for v in sys.argv[2:]); out = o.pop('out', None); cells = [float(v) for v in o.pop('cell', '1').split('/')]; fresh = int(o.pop('fresh', '0')); k0 = {k: float(v) for k, v in o.items()}
for n in sys.argv[1].split(','):
    for c in cells:
        try:
            S = Scene(D+'/scenes/%s.json' % n); keep = []; pt = F.Form.points
            def points(s): p = pt(s); keep.append(p); return p
            F.Form.points = points; t = time.time(); r = F.solve(S, c, **k0); t1 = time.time(); F.Form.points = pt; f = r['form']; E, Q, k = est.number(F, f, None if fresh else keep[0]); t2 = time.time(); P = r['P']; z, own = score8.refer(S, D+'/refs'); q = score8.compare(S, P, z['P'])
            m = [j for j, l in enumerate(S.loads) if l.get('main', True) and l['name'] != 'old']; one = 100*np.diag(E)/np.diag(P); mx = score8.mixtures((P+E)[np.ix_(m, m)], P[np.ix_(m, m)]); pl = 100*(np.diag(z['P'])/np.diag(P)-1)
            A_ = np.array([b.area for b in S.bodies]); bad = 100*max(abs(f.area[1:1+len(A_)]/A_-1).max(), abs(f.area[0]/(np.prod(S.room)-A_.sum())-1)); import resource; d = dict(res=f.res, area=bad, gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2), form=F.__name__, single=q['single'], scene=n, cell=c, opt=k0, verdict=score8.verdict(q, own, c), worst=q['worst'], mix=q['mix'], est=max(one[m]), est_mix=mx[1], one={S.names[j]: [round(one[j], 2), round(pl[j], 2)] for j in m}, n=r['n'], new=k, cg={n: [round(max((100*np.diag(B)/np.diag(P)-100)[m]), 3), round(score8.mixtures(B[np.ix_(m, m)], P[np.ix_(m, m)])[1], 3)] for n, B in Q.items()}, t=[round(t1-t, 1), round(t2-t1, 1)], warn=r['warn'], hold=q.get('hold_vector')); print('%-13s %-4g %-10s miss %6.2f mix %6.2f %6.2f | number %6.2f mix %6.2f | steps %s | n %d new %d t %.0f+%.0f %s %s' % (n, c, d['verdict'], d['worst'], *d['mix'], d['est'], d['est_mix'], ' '.join('%d: %.2f %.2f' % (n, *v) for n, v in d['cg'].items()), d['n'], d['new'], *d['t'], ' '.join('%s %.2g/%.2g' % (a, *b) for a, b in d['one'].items()), ('W' if r['warn'] else '')+' gib %s' % d['gib']), flush=True)
        except Exception as ex: import traceback; traceback.print_exc(); d = dict(form=F.__name__, scene=n, cell=c, opt=k0, failed=repr(ex)[:300])
        if out: open(out, 'a').write(json.dumps(d)+'\n')
