import sys, json, numpy as np, time, traceback, ref
from iface import examples, points
from own import own
E = {**examples(), **own()}; fo = open(sys.argv[1], 'a')
for c in ' '.join(sys.argv[2:]).split('/'):
    a = c.split(); sc = E[a[1]]; t = time.time(); r = dict(case=c.strip())
    try:
        if a[0] == 'rest':
            P, _ = points(sc, n=6); o = ref.rest(sc, float(a[2]), None, pts=P, p=int(a[3]), eps=float(a[4])); r.update(R=np.array(o['R']).tolist(), u=np.array(o['u']).tolist(), n=o.get('n'))
        else:
            dt, n = float(a[5]), int(a[6]); o = ref.path(sc, float(a[2]), None, dt, n, None, 10 ** 9, p=int(a[3]), eps=float(a[4])); r.update(F=np.array(o['F']).tolist(), q=np.array(o['q']).tolist(), pose=np.array(o['pose']).tolist())
        print(c, round(time.time() - t), r.get('n'), np.diag(np.array(r['R'])).round(4).tolist() if 'R' in r else np.array(r['F'])[:3].tolist(), flush=True)
    except Exception: r['error'] = traceback.format_exc()[-600:]; print(c, r['error'], flush=True)
    fo.write(json.dumps(r) + '\n'); fo.flush()
