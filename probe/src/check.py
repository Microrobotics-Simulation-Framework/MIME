"""check.py OUT SCENE...: the check of impossible motions on built scenes (sealed:I, leaky:I, valid:I)"""
import json, os, sys, time, traceback, warnings
import numpy as np
import rooms, scene, sets
from parts import Body, Ellipsoid
warnings.simplefilter('ignore')


def shapes(c):
    return [Body([scene.part(p) for p in b['parts']], b['centre'], b['length']) for b in c['bodies']], Ellipsoid(c['cavity']['c'], c['cavity']['r'])


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for q in sys.argv[2:]:
        c, t = sets.get(q), time.process_time()
        o = dict(scene=q, kind=c['kind'], room=c['note'].get('room'))
        try:
            R = rooms.Rooms(*shapes(c))
            M = np.array(c['move'], float)
            M = M[:, None] if M.ndim == 1 else M
            N, E, bad, mark = R.judge(M)
            o.update(rooms=R.nr, volume=R.vol.tolist(), net=N.tolist(), err=E.tolist(), bad=bool(bad.any()), marks=int(mark.sum()), all_net=R.net.tolist(), all_err=R.err.tolist(), free=int(R.free().shape[1]))
            try:
                R.refuse(M)
                o['said'] = 'possible'
            except rooms.ImpossibleMotion as x:
                o['said'] = 'refused'
                o['text'] = str(x)
        except Exception as x:
            o['said'] = 'cannot tell: %s %s' % (type(x).__name__, x)
            traceback.print_exc()
        o['seconds'] = time.process_time() - t
        json.dump(o, open('%s/%s.json' % (sys.argv[1], q.replace(':', '_')), 'w'))
        print(q, o['kind'], 'a %s' % o['room'], 'rooms', o.get('rooms'), o['said'][:90], 'net', None if 'net' not in o else '%.1e' % np.abs(o['net']).max(), 'err', None if 'err' not in o else '%.0e' % np.max(o['err']), 'marks', o.get('marks'), '%.0f s' % o['seconds'], flush=True)
