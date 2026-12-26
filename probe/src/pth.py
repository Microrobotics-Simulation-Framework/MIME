"""two bars end to end moving slantwise: force a step in the second code and copies of it. python pth.py out.jsonl JOB,..
JOB = form:level:t0:t1:dx:dy:gapfactor[:extra]   level l: step 1/8 / 4^l (half levels allowed); dx, dy added to the lattice place; extra n14 (more points), soft (weights with two smooth slopes)"""
import sys, os, json, time, traceback, numpy as np
FORM = sys.argv[2]
if FORM[0] == 'M': sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mend'))
import zpot, zpot_space as Z, iface
if FORM[0] == 'M': Z.OPT.update(way=int(FORM[1]), mid=int(FORM[2]))
A0, A1, Y0, Y1 = 2.7884138771193623, 4., 2.8698952518188507, 3.1301047481811493; B0, B1, C0, C1 = 4.030911348058281, 5.242497470938919, 2.892407318576951, 3.1526168149392495; OFF = (.6278542214104068, .17251578996134775)
def scene(g):
    d = (B0-A1)*(g-1); r = lambda x0, x1, y0, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]; S = []
    for b, (x0, x1, y0, y1) in enumerate(((A0, A1, Y0, Y1), (B0+d, B1+d, C0, C1))): p = r(x0, x1, y0, y1); S.append(dict(body=b, ref=[(x0+x1)/2, (y0+y1)/2], disc=None, rim=[p], conv=[p]))
    return iface.scene('', '', iface.wall(iface.rect(0, 0, 9., 6.)), S, [dict(v=[.6, .8, 0.])]*2, rho=100.)
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for job in sys.argv[3].split(','):
        q = job.split(':'); t = time.time(); r = dict(form=FORM, job=job); base = dict(Z.OPT)
        try:
            dt = .125/4**float(q[0]); t0, t1 = float(q[1]), float(q[2]); N = int(round((t1-t0)/dt)); x = q[6:]
            if 'n14' in x: Z.OPT.update(nq=14, nqo=11, nlow=10)
            if 'soft' in x: assert FORM[0] == 'M'; Z.OPT.update(soft=1)
            if 'n14' in x and 'soft' in x: pass
            a = zpot.path(scene(float(q[5])), h=1., off=(OFF[0]+float(q[3]), OFF[1]+float(q[4])), dt=dt, steps=N, t0=t0, count=0, exact=True, tell='tell' in x)
            r.update(dt=dt, t0=t0, **{k: np.round(np.asarray(a[k], float), 9).tolist() for k in ('F', 'K', 'Kw', 'Kd', 'D', 'Dr')})
        except Exception: r['bad'] = traceback.format_exc()[-700:]
        Z.OPT.clear(); Z.OPT.update(base); r['sec'] = round(time.time()-t); fo.write(json.dumps(r)+'\n'); fo.flush(); print(FORM, job, r['sec'], r.get('bad'), flush=True)
