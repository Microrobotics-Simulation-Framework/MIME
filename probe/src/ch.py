"""ch.py RADIUS GAPS LEV NA NB FORMS PRESS CS TURNS [n=5 pts, a=0,1280, bad=1, cond=1]: forces against the judge for a list of charges c; rings turned TURNS times (first turn = the plain scene)"""
import sys, json, os, time, resource
from gv import *
r, gaps, lev, nA, nB, forms, press, cs, N = float(sys.argv[1]), [float(z) for z in sys.argv[2].split(',')], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6].split(','), sys.argv[7].split(','), [float(z) for z in sys.argv[8].split(',')], int(sys.argv[9])
o = dict(z.split('=') for z in sys.argv[10:]); ref = json.load(open('refs.json')); os.makedirs('out', exist_ok=True); al = [float(z) for z in o.get('a', '0,1280').split(',')]
for gap in gaps:
    for fo in forms:
        for pr in press:
            g = np.random.default_rng(5); E = {}; S = {}
            for i in range(N):
                t = time.time(); u = (g.uniform(), g.uniform()) if i else (0, 0); A, B, R = scene(gap, r, lev, nA, nB, ang=(.1+u[0]*2*PI/nA, .2+u[1]*2*PI/nB)); F = Flow(A, B, R, fo, o.get('h', 'cubic'), n=int(o.get('n', 5)), press=pr)
                for a in al:
                    D = np.diag(np.array(ref['d%g %g %g' % (r, gap, a)]))
                    for c in cs: q = F.solve(a, c, o.get('bad') == '1'); E.setdefault((a, c), []).append(100*(np.diag(q['R'])/D-1)); S[a, c] = (q['share'], q['rounds'], q['last'], q['nv'], q['np'], q['npts'], F.cond(a, c) if o.get('cond') == '1' else 0)
            for (a, c), e in E.items():
                e = np.array(e); s = S[a, c]; d = dict(r=r, gap=gap, lev=lev, nA=nA, nB=nB, form=fo, press=pr, a=a, c=c, N=N, n=int(o.get('n', 5)), bad=o.get('bad', '0'), first=e[0].round(3).tolist(), lo=e.min(0).round(3).tolist(), hi=e.max(0).round(3).tolist(), worst=round(float(np.nanmax(abs(e))), 3), share=(100*s[0]).round(3).tolist(), rounds=s[1], last=s[2], nv=s[3], np=s[4], npts=s[5], cond=s[6], mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024, secs=round(time.time()-t, 1))
                print('g%-6g L%d %4d/%4d %s %-4s a%-5g c%-6g' % (gap, lev, nA, nB, fo, pr, a, c), ' '.join('%8.3f' % z for z in e[0]), '| worst %.3f' % d['worst'], '| share', ' '.join('%.2f' % z for z in d['share'][:3]), 'rd%d %.0e n%d+%d %s %.0fs' % (s[1], s[2], s[3], s[4], '%.1e' % s[6] if s[6] else '', d['secs']), flush=True); open('out/ch.jsonl', 'a').write(json.dumps(d)+'\n')
