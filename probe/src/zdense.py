"""The second form (copy, unchanged) in dense fluid from rest: python zdense.py OUT key=.. a=.. h=.. [lat=3]"""
import sys, json, time, numpy as np, iface, fresh, zpot, zpot_space as zs
zs.OPT.update(nq=14, nqo=10, nlow=9)
if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[2:]); out = open(sys.argv[1], 'a'); LT = [tuple(fresh.OFF), (.37, .21), (.05, .62), (.5, .9), (.71, .13), (.93, .48)]
    for key in kw['key'].split(','):
        for h in map(float, kw['h'].split(',')):
            for il in range(int(kw.get('lat', 3))):
                sc, o0 = fresh.get(key); off = np.array(o0) if il == 0 else np.array(LT[il]) * h
                for a in map(float, kw['a'].split(',')):
                    t = time.time(); r = dict(key=key, h=h, lat=il, a=a, fac='secondform')
                    try:
                        nb = iface.nbody(sc); S = iface.placed(sc, np.zeros((nb, 3))); (bit, _), = zpot.alive_bits(sc); s = zs.Space(sc, bit, S, h, off, rho_dt=a); sv = zs.Solver(s); A = sv.A; U = np.eye(3 * nb); X = zs.direct(A, U); R = sum((R_ @ X[ix] + T @ U).T @ (R_ @ X[ix] + T @ U) for R_, T, ix in zip(A.R, A.T, A.ix)); c = zpot.counts(s, sv, 0); r.update(R=R.tolist(), held=int(c['gathered']), n=int(c['unknowns']))
                    except Exception as e: r['stop'] = repr(e)[:120]
                    r['t'] = round(time.time() - t, 1); out.write(json.dumps(r) + '\n'); out.flush(); print({k: v for k, v in r.items() if k != 'R'}, flush=True)
