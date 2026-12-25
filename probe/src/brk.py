"""two-sided bounds beside the readings: python brk.py OUT.jsonl SET I N (the bound code reads the geometry only)"""
import sys, json, time, traceback, numpy as np, bnd, model as M, space as SP, cases, filmlift as FL
LAT = dict(coarse=dict(rho=6.4, K_max=0), half=dict(h=.5, rho=6.4, K_max=0), rule=dict(rho=1.6, K_max=9))
def bounds(j, name):
    SP.WAY, SP.ARM, SP.ZERO, SP.FILMQ, SP.SEE = (4, 3, 1), 'B0', 1, 0, None; o = LAT[name]; h = o.get('h', 1.); s = M.Scene(cases.build(j), cases.at(j['pose'], h), {**M.OPT, **o}); g = s.geom(); r = {}
    f = FL.Films(s, g); SP.SEE = [np.concatenate([q.Me for q in f.ring]), 6. * np.concatenate([np.r_[l, l[-1]] for l in (np.diff(q.s) for q in f.ring)])]
    for k, fn in (('U', lambda: bnd.upper(s, g)), ('L', lambda: bnd.lower(s, g, opt=dict(scale=.5)))):
        t = time.time()
        try: r[k] = np.asarray(bnd.world(s, fn()[0])).tolist()
        except Exception as e: r[k + '_error'] = repr(e)[:200] + traceback.format_exc(limit=-2)[-300:]
        r[k + '_s'] = round(time.time() - t, 1)
    return r
if __name__ == '__main__':
    out, name, i, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for j in cases.SETS[name]()[i::n]:
        r = dict(j, **bounds(j, j['lat'])); open(out, 'a').write(json.dumps(r) + '\n'); print({k: v for k, v in r.items() if k not in 'UL'}, *[np.diag(r[k]) for k in 'UL' if k in r], flush=True)
