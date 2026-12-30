"""rf.py SCENE key=value: the fitted mesh, rebuilt as the bodies move, on a drawn scene; json to out/. order=1: plain backward steps"""
import sys, json, os, time, resource, numpy as np, run, sc
def main(a):
    o = dict(v.split('=') for v in a[1:]); tag = o.pop('out', 'r-' + '-'.join(a).replace('=', '')); dt = float(o.pop('dt', .00625)); od = int(o.pop('order', 2)); f = float(o.pop('f', 1)); geo = dict(lay=.02, laywall=.05); geo.update({k[2:]: float(o.pop(k)) for k in list(o) if k.startswith('g_')}); d = sc.load(a[0]); S = sc.ref(d, o); assert not o, o; os.makedirs('out', exist_ok=True); t0 = time.time(); m = run.March(S, dt, order=od, f=f, geo=geo); R = []
    for i in range(round(S['T'] / dt)): r = m.step(); R.append(dict(t=r['t'], F=(-np.array(r['F'])).tolist(), E=r['E'], work=r['work'], diss=r['diss'], n=r['n'], skew=r['skew'], book=r['book'])); json.dump(R, open('out/%s.json' % tag, 'w')) if i % 10 == 0 else None
    json.dump(R, open('out/%s.json' % tag, 'w')); print(tag, 'steps', len(R), 'n', R[-1]['n'], 'rebuilt', m.nreb, 'sec %.0f GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
