"""references by bie.py for a list of the first set's cases.  python rescore.py OUT I N [case ...]"""
import sys, json, time, resource, numpy as np, sets, run, conv, refq
out, i, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); H = [j for j in sets.SETS['held']() if j['kind'] != 'ell']; H = [j for j in H if str(j['case']) in sys.argv[4:]] if len(sys.argv) > 4 else H[i::n]
for j in H:
    t = time.time(); r = dict(case=j['case'], tag=j['tag'], kind=j['kind'], par=j['par'])
    try: C, c = conv.scene(run.case(j)); r.update(refq.two(C, c))
    except Exception as e: r['error'] = repr(e)[:300]
    r.update(wall=round(time.time() - t, 1), peak=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); open(out, 'a').write(json.dumps(r) + '\n'); print(r['case'], r['tag'], r['par'], np.diag(r['R']) if 'R' in r else r['error'], r.get('asym'), r.get('change'), r.get('err'), r.get('nodes'), r['wall'], r['peak'], flush=True)
