"""run.py CASE: tab RADIUS GAP LEVEL NA FORM H [opts]. One json line a point."""
import sys, json, time, os, resource, numpy as np
from gv import *
REF = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'refs.json'))); os.makedirs('out', exist_ok=True)
def tab(r, gap, lev, nA, form, h, o):
    t = time.time(); A, B, R = scene(gap, r, lev, nA or None, int(o.get('nB', 0)) or None, mirror=o.get('mir') == '1', dx=float(o.get('dx', 0))); F = Flow(A, B, R, form, h, n=int(o.get('n', 5)), kp=int(o.get('kp', 1)), press=o.get('press', 'same')); c = F.constant()[:4].tolist() if o.get('const', '1') == '1' else None
    for a in (0., 1280.):
        q = F.solve(a); ref = np.array(REF['d%g %g %g' % (r, gap, a)]); e = 100*(np.diag(q['R'])/np.diag(ref)-1); d = dict(r=r, gap=gap, lev=lev, nA=A.nth, nB=B.nth, form=form, h=h, a=a, err=np.round(e, 4).tolist(), worst=float(abs(e).max()), const=c, F=np.diag(q['R']).tolist(), **{k: q[k] for k in ('nv', 'np', 'npts', 'area', 'rounds', 'last', 'leak')}, opt=o)
        if o.get('cond') == '1': d['cond'] = float(F.cond(a))
        d['secs'] = round(time.time()-t, 1); d['mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024; print(json.dumps(d), flush=True)
        with open('out/%s.jsonl' % os.environ.get('OUT', 'tab'), 'a') as f: f.write(json.dumps(d)+'\n')
if __name__ == '__main__':
    o = dict(z.split('=') for z in sys.argv[6:])
    for g in sys.argv[2].split(','):
        for l, n in [z.split(':') for z in sys.argv[3].split(',')]: tab(float(sys.argv[1]), float(g), int(l), int(n), sys.argv[4], sys.argv[5], o)
