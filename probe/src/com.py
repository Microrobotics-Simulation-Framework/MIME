"""scenes, options and records shared by the solvers"""
import json, sys, os, time, resource, numpy as np
from geom import Ellipsoid
from d3geo import bodies
class Case:
    def __init__(s, nm, kw):
        c = s.c = json.load(open(kw.get('set', 'poses.json')))[nm]; s.nm, s.kw = nm, kw; s.t = time.time(); sh = np.zeros(3) if 'move' not in kw else np.random.default_rng([int(kw['move'])]).random(3) - .5; s.sh = sh
        for b in c['bodies']:
            b['centre'] = (np.array(b['centre']) + sh).tolist()
            for p in b['parts']: p['c'] = (np.array(p['c']) + sh).tolist()
        s.cav = Ellipsoid(np.array(c['cavity']['c']) + sh, c['cavity']['r']); s.mid = np.array(c['mid']) + sh; s.b = bodies(c); s.h = float(kw.get('h', 1)); s.m = float(kw.get('m', 3)); s.L = int(kw.get('L', c['L'])); s.M = np.array(list(c['loads'].values())).T; s.nt = len(s.M); q = [x for y in c['points'] for x in y]; s.at = np.array([i for i, x in enumerate(q) if x is not None]); s.X = np.array([x for x in q if x is not None]) + sh
    def put(s, form, D, V, **o):
        """D: nt x nt; V: (points, 3, nt) unit motions"""
        os.makedirs('out', exist_ok=True); V = np.asarray(V); o.update(case=s.nm, form=form, opts=s.kw, D=np.asarray(D).tolist(), F=np.diag(s.M.T @ (.5 * (D + np.transpose(D))) @ s.M).tolist(), at=s.at.tolist(), V=np.round(np.einsum('nct,tm->ncm', V, s.M), 9).tolist(), seconds=time.time() - s.t, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        json.dump(o, open('out/%s_%s%s.json' % (form, s.nm, s.kw.get('tag', '')), 'w'), default=lambda v: v.item()); print(form, s.nm, s.kw, np.round(o['F'], 4).tolist(), 'peak %.2f GiB %.0f s' % (o['peak'] / 2**30, o['seconds']), {k: v for k, v in o.items() if k in ('n', 'steps', 'reason', 'res', 'asym', 'points', 'direct', 'inside')}, flush=True)
def args(): return sys.argv[1], dict(a.split('=') for a in sys.argv[2:])
