"""python go.py DO OUT SEED case ... : DO of  m (answer, upper side, lower side on the answer's leaves), v (upper side alone), u (the frozen upper side), h (lower side on half leaves), z (the frozen lower side, both trees), r (reference)"""
import sys, json, time, resource, traceback, numpy as np, sets3, run, bnd, bndf, conv
run.case = sets3.case; M = run.M
def pk(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
def scene(j): M.Scene.cells = bnd.ORIG; run.SP.WAY = run.WAY['W']; run.SP.ARM, run.SP.ZERO = run.SET['W']; s = M.Scene(run.case(j), tuple(j['pose']), {**M.OPT, **run.RULE, **j['kw']}); return s, s.geom()
def low(B, j, half): s, g = scene(j); o = {**run.FLOOR, 'K_max': int(s.opt['K_max']) + 1} if half else None; L, i, _ = B.lower(s, g, tree=B.tree_of(s, o)); return dict(R=B.world(s, L).tolist(), info=i)
def up(B, j): s, g = scene(j); U, i, _ = B.upper(s, g, tree=bnd.tree_of(s)); i.pop('c'); i['RUs'] = [np.diag(bnd.world(s, q)).tolist() for q in i['RUs']]; return dict(R=bnd.world(s, U).tolist(), info=i)
def ans(j): K, q, _, _ = run.answer(j, j.get('pad', 0), j['kw']); return dict(R=K.tolist(), info=q)
def two(j): K, q, _, _ = run.answer(j, j.get('pad', 0), {**j['kw'], 'scale': .5}); return dict(R=K.tolist(), info=q)
def ref(j):
    import bie, refq; c = conv.scene(run.case(j)); r = {}
    try: r = bie.two(*c)
    except Exception as e: r = dict(e=repr(e)[:200])
    if 'R' not in r or not np.all(np.abs(np.diag(np.array(r['R']))) < 1e8) or max(r['err']) > 1e-5:
        try: q = refq.two(*c); r = q if 'R' not in r or max(q['err']) < max(r['err']) else r
        except Exception as e: r['q'] = repr(e)[:200]
    return r
DO = dict(m=(('F', ans), ('U', lambda j: up(bndf, j)), ('L', lambda j: low(bndf, j, 0))), h=(('H', lambda j: low(bndf, j, 1)),), u=(('U0', lambda j: up(bnd, j)),), v=(('U', lambda j: up(bndf, j)),), z=(('ZL', lambda j: low(bnd, j, 0)), ('ZH', lambda j: low(bnd, j, 1))), r=(('E', ref),), t=(('T', two),))
if __name__ == '__main__':
    do, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3], 0); H = sets3.draw(seed)
    for c in map(int, sys.argv[4:]):
        for d in do:
            if d == 'q': bnd.C['chk'] = ((12, 1e-7),); continue                 # one check of the upper side's integral instead of two
            for n, f in DO[d]:
                t = time.time(); r = dict(case=c, what=n)
                try: r.update(f(H[c]))
                except Exception as e: r.update(error=repr(e)[:300], tb=traceback.format_exc(limit=-3)[-500:])
                r.update(wall=round(time.time() - t, 1), peak=pk()); open(out, 'a').write(json.dumps(r) + '\n'); print(c, H[c]['tag'], H[c]['kind'], H[c]['par'], H[c]['pose'], H[c]['kw'], n, np.diag(np.array(r['R'])) if 'R' in r else r.get('error'), r.get('err'), r.get('info', {}).get('rounds'), r['wall'], r['peak'], flush=True)
