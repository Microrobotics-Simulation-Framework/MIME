"""work matrices: python acc.py FORM H A,A.. KEY,KEY.. [more]  -> out/acc_*.json; a = density over step"""
import sys, json, os, time, zlib, numpy as np, near, iface, fresh
def setmore(fm):
    if fm == 'V': import vform; vform.OPT.update(nq=16, nqo=6, k=.25, floor=.01)
    elif fm == 'Z': import zpot_space; zpot_space.OPT.update(nq=14, nqo=10, nlow=9)
    elif fm == 'P': import present; present.NG = 14
def matrix(F, sc, off, h, a):
    n = 3*iface.nbody(sc); u = np.eye(n); D = {(i, j): (u[i]+u[j] if i != j else u[i]) for i in range(n) for j in range(i, n)}
    E, _ = F.near(sc, np.zeros((n//3, 3)), off, h, [d.reshape(-1, 3).tolist() for d in D.values()], [None]*len(D), a, np.zeros((1, 2))); E = dict(zip(D, 2*E)); return np.array([[E[i, i] if i == j else (E[min(i, j), max(i, j)]-E[i, i]-E[j, j])/2 for j in range(n)] for i in range(n)])
if __name__ == '__main__':
    fm, h, more = sys.argv[1], float(sys.argv[2]), 'more' in sys.argv; F = near.FORMS[fm](); os.makedirs('out', exist_ok=True); o = []
    if more: setmore(fm)
    for key in sys.argv[4].split(','):
        sc, off = fresh.get(key)
        for a in map(float, sys.argv[3].split(',')):
            t = time.time(); r = dict(key=key, a=a, h=h, form=fm, more=more)
            try: r['R'] = matrix(F, sc, off, h, a).tolist(); r['n'] = int(F.info['unknowns']); r['res'] = float(F.info.get('res', 0)); r['cells'] = len(F.info['sizes'])
            except Exception as e: r['stop'] = repr(e)[:200]
            r['sec'] = round(time.time()-t); o.append(r); print(json.dumps(r), flush=True); json.dump(o, open('out/acc_%s_%g_%d_%x.json' % (fm, h, more, zlib.crc32(' '.join(sys.argv[3:5]).encode())), 'w'))
