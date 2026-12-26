"""python one.py CASES HS AS ARMS [key=value ..]: one step from rest. ARMS: f frozen arithmetic, m the two mends, sX strip spacing X (cells), sX/D depth D. Least energy at the case's speed; force; three smallest row values (all, corner only, strip only) at a = 0"""
import sys, os, json, time, numpy as np, vel
from cases import CASE
def arm(n):
    vel.OPT.update(strip=0., depth=1., room=n[0] == 'r', always=True, sum='drop')
    if n == 'f': vel.OPT.update(always=False, sum='guard')
    elif n[0] in 'sr': z = n[1:].split('/'); vel.OPT.update(strip=float(z[0]), depth=float(z[1]) if len(z) > 1 else 1.)
if __name__ == '__main__':
    for z in sys.argv[5:]: k, v = z.split('='); vel.OPT[k] = type(vel.OPT[k])(float(v))
    os.makedirs('out', exist_ok=True); o = []
    for c in sys.argv[1].split(','):
        sc, P, off, U = CASE[c](); U = np.array(U)
        for h in map(float, sys.argv[2].split(',')):
            for n in sys.argv[4].split(','):
                arm(n)
                for a in map(float, sys.argv[3].split(',')):
                    t = time.time(); R, s = vel.work(sc, P, off, h, a); r = dict(case=c, h=h, arm=n, a=a, E=float(.5*U@R@U), F=(R@U).tolist(), R=R.tolist(), res=s.res, off=float(np.abs(s.R2-R).max()/np.abs(R).max()), nst=s.nst, nq=s.N)
                    if a == 0 and s.nr < 700: r['hold'] = s.hold()
                    r['sec'] = round(time.time()-t, 1); o.append(r); print(json.dumps({k: v for k, v in r.items() if k != 'R'}), flush=True)
    json.dump(o, open('out/one_%s.json' % '_'.join(x.replace(',', '-').replace('/', 'd') for x in sys.argv[1:]), 'w'))
