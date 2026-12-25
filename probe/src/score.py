"""python score.py bracket|ref OUT I N [case ...] : the frozen answer and its two sides, or my reference, for every N-th fresh case"""
import sys, json, time, resource, traceback, numpy as np, fresh, conv
from fseed import SEED
def pk(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
def bracket(j):
    import run; run.case = lambda q: fresh.case(q, q.get('move', 0.)); r = run.run(dict(j, do='ab', two=0))
    if 'F' in r and 'U' not in r:                                          # the lower side stopped: the upper side alone, same calls
        try: s = run.M.Scene(run.case(j), tuple(j['pose']), {**run.M.OPT, **run.RULE, **j['kw']}); run.M.Scene.cells = run.bnd.ORIG; T = run.bnd.tree_of(s); U, iu, _ = run.bnd.upper(s, s.geom(), tree=T); r['RUonly'] = run.bnd.world(s, U).tolist(); r['Uonly'] = np.diag(run.bnd.world(s, U)).tolist()
        except Exception as e: r['upper_error'] = repr(e)[:200]
    for name, f in (('two0.5', lambda: run.answer(j, j['pad'], {**j['kw'], 'scale': .5})), ('plant', lambda: run.answer(dict(j, move=.03 * j['par'].get('gap', .01)), j['pad'], j['kw']))):
        if 'F' not in r or (name == 'plant' and j['case'] % 4): continue
        try: r[name] = np.diag(f()[0]).tolist()
        except Exception as e: r[name + '_error'] = repr(e)[:200]
    r['peak'] = pk(); return r
def ref(j):
    import refq; r = dict(case=j['case'], tag=j['tag'], kind=j['kind'], par=j['par'])
    try: r.update(refq.two(*conv.scene(fresh.case(j))))
    except Exception as e: r.update(error=repr(e)[:300], tb=traceback.format_exc(limit=-3)[-500:])
    return r
def bare(j): import run; run.case = lambda q: fresh.case(q, q.get('move', 0.)); return run.run(dict(j, do='ab', two=0))
def refd(j): import bie; return dict(case=j['case'], tag=j['tag'], kind=j['kind'], par=j['par'], **bie.two(*conv.scene(fresh.case(j))))
if __name__ == '__main__':
    do, out, i, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); H = fresh.draw(SEED); H = [H[int(k)] for k in sys.argv[5:]] if len(sys.argv) > 5 else H[i::n]
    for j in H:
        t = time.time(); r = dict(bracket=bracket, ref=ref, refd=refd, bare=bare)[do](j); r['wall'] = round(time.time() - t, 1); r['peak'] = pk(); open(out, 'a').write(json.dumps(r) + '\n'); print(r['case'], r['tag'], r['kind'], r['par'], r.get('F'), r.get('U'), r.get('L'), r.get('err'), r.get('nodes'), r.get('error'), r['wall'], r['peak'], flush=True)
