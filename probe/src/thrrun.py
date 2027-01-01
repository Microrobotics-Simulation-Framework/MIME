"""thrrun.py SCENE POINT dt=.05 th=.875 mm=2 c3=each at=mid wind=line [fault=1 level= T=]: one told scene in the form's program -> out/*.json"""
import sys, os, json, time, resource, numpy as np, scene10 as sc, form as fo, step as st, thr
def main(a):
    o = dict(z.split('=', 1) for z in a[2:]); tag = '-'.join(a).replace('=', '').replace('scenes_', ''); d = sc.load(a[0], o.pop('file', None)); rho = dict(d['rho'], REST=0.)[a[1]]; dt = eval(o.pop('dt')); kw = dict(th=float(o.pop('th', .875)), mm=int(o.pop('mm', 2)), carry3=o.pop('c3', 'each'), at=o.pop('at', 'mid'), wind=o.pop('wind', 'line'), passes=int(o.pop('passes', 1)), end=bool(int(o.pop('end', 0))), fault=int(o.pop('fault', 0))); T = float(o.pop('T', d['T'])); f = dict(level=float(o.pop('level', 1)), **{k: float(v) for k, v in o.items()})
    if a[1] == 'HARD': f.setdefault('n', 64)
    F = fo.Form(d['room'], d['bodies'], rho, d['mu'], **f); m = thr.March3(F, d['q0'], sc.pose(d), sc.rate(d), alarm=False, **kw); tag = tag.replace('/', '_'); os.makedirs('out', exist_ok=True); t0 = time.time(); end = 'done'; n = int(round(T/dt))
    dump = lambda: json.dump(dict(scene=a[0], point=a[1], step=dt, options=a[2:], amounts=F.n, end=end, R=[dict(t=h['t'], F=h['force'].tolist(), push=h['push'].tolist(), parts=h['parts'], E=h['energy'], rise=h['rise'], work=h['work'], loss=h['loss'], book=h['book']) for h in m.hist]), open('out/%s.json' % tag, 'w'))
    try:
        for i in range(n):
            h = m.advance(dt)
            if i < 3 or i % 5 == 4: print(tag, i+1, '%.4f' % h['t'], np.array2string(h['force'], precision=4, max_line_width=200), 'rise %.1e of %.3g books %.0e wall %.1f' % (h['rise'], h['work'], h['book'], h['wall']), flush=True); dump()
    except st.Stop as e: end = 'STOP at t %.4f: %s' % (m.t, e)
    dump(); print(tag, end.upper(), len(m.hist), 'sec %.0f GB %.2f' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
