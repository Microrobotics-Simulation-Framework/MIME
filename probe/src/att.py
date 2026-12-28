"""att.py OUT key=value ...: marches and one-pose solves of the box / ball code with own drivers.
do=march: speeds from a schedule or a free body, step sizes from a schedule, lattice fixed or carried with the body.
do=rest : one pose, several density/step, points, ridges, lattice places."""
import sys, os, json, time
import numpy as np
a = dict(do='march', nl='4,1', room='box:5,4,4', body='box:.75,.6,.5', c='2,2.07,1.9', w='0,0,0', org='0,0,0', h='1', n='0', ridge='', rho='1000', dts='.01*20', v='1,0,0', om='0,0,0', sched='', carry='0', start='slow', free='', load='0,0,0,0,0,0', k2='0', ns='0', rs='1e-13', orgs='', cs='', ws='', fix='0', ladder='', setk='')
a.update(q.split('=', 1) for q in sys.argv[2:]); os.environ['NL'] = a['nl']
if a['nl'].count(',') == 2: import mv3b as mv3       # the other frozen set
else: import mv3
vec = lambda t: np.array([float(x) for x in t.split(',')])
def shape(t):
    r = t.split(':'); return ('box', tuple(vec(r[1]))) if r[0] == 'box' else (('ball', float(r[1])) if len(r) == 2 else ('ball', tuple(vec(r[1])), float(r[2])))
def listed(t): return [float(v) for q in t.split('_') for v in [q.split('*')[0]] * int((q.split('*') + ['1'])[1])]
sc = mv3.Scene(shape(a['room']), shape(a['body'])); h = float(a['h']); out = dict(args=a, vol=float(sc.vol), rows=[]); n = int(a['n'])
if a['ridge']: mv3.OPT['ridge'] = float(a['ridge'])
if a['ladder']:                                                     # other lengths: ratio between the three; setk: the smallest one kept for the whole march
    g_ = float(a['ladder']); mv3.lengths = lambda k2, h: tuple((float(a['setk']) if a['setk'] else 1 / np.sqrt(k2) if k2 else 1e3) * g_ ** j for j in range(3))
elif a['setk']:
    l_ = mv3.lengths; mv3.lengths = lambda k2, h: l_(float(a['setk']) ** -2, h)
def save(o): out['rows'].append(o); json.dump(out, open(sys.argv[1], 'w'))


class Old:
    """a solved field read at any points: finds the half cells of its own lattice"""
    def __init__(s, f): s.f = f
    def at(s, X, q=None):
        f = s.f; Q = np.floor((X - f.org) / f.h * 2 - .5).astype(int); o = np.empty((len(X), 8)); u, j = np.unique(Q, axis=0, return_inverse=True); j = j.ravel()
        for i, k in enumerate(u): m = np.flatnonzero(j == i); o[m] = f.at(np.ascontiguousarray(X[m]), tuple(int(v) for v in k))
        return o


def march():
    c, R, org = vec(a['c']), mv3.turn(vec(a['w'])), vec(a['org']); rho = float(a['rho']); dts = listed(a['dts']); base = np.concatenate([vec(a['v']), vec(a['om'])]); f = vec(a['free']) if a['free'] else None; load = vec(a['load'])
    sch = listed(a['sched']) if a['sched'] else [1.] * len(dts); U = base.copy(); M = None; off = org - c; Kp = 0.
    if a['start'] == 'slow': s = mv3.System(sc, h, org, c, R, 0., None, n); S = s.solve(); s.X[:, :, 6] = 0; fl = s.flow(U); Kp = float(s.energies(fl, rho)[0]); old = Old(fl); save(dict(t=0., S=S.tolist(), K=Kp))
    else: old = None; U = U * 0
    t = 0.
    for k, dt in enumerate(dts):
        t0 = time.time(); t += dt; Un = base * sch[k]; V = U if f is not None else Un; c, R = (c, R) if a['fix'] == '1' else (c + dt * V[:3], mv3.turn(dt * V[3:]) @ R)
        if a['carry'] == '1': org = c + off
        try:
            s = mv3.System(sc, h, org, c, R, rho / dt, old, n); S = s.solve()
        except Exception as e: save(dict(t=t, c=c.tolist(), error=repr(e)[:200])); print('ERROR', repr(e)[:200], flush=True); return
        o = dict(t=t, dt=dt, c=c.tolist(), R=R.tolist(), org=org.tolist())
        if f is not None:
            M = np.zeros((6, 6)); M[:3, :3] = f[0] * np.eye(3); M[3:, 3:] = R @ np.diag(f[1:]) @ R.T
            Un = np.linalg.solve(S[:6, :6] + M / dt, load + M @ U / dt - S[:6, 6]); o['Kb'] = float(Un @ M @ Un / 2); o['Kb0'] = float(U @ M @ U / 2); o['W'] = float(load @ Un) * dt
        F = S[:6, :6] @ Un + S[:6, 6]; fl = s.flow(Un); e = s.energies(fl, rho); corner = c + (R @ (np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1) * np.array(sc.body[1])[..., None])).T if sc.body[0] == 'box' else np.array([c - sc.body[1], c + sc.body[1]])
        o.update(U=Un.tolist(), F=F.tolist(), K=e[0], Kw=e[1], Kd=e[2], D=e[3], Kp=Kp, S=S.tolist(), dvol=s.vol - sc.vol, left=float(s.left.max()), cg=len(s.cg), Dr=s.Dr.tolist(), big=s.big, cells=len(s.cells), points=s.np, fill=s.fill, gap=float(min((corner - sc.lo).min(), (sc.hi - corner).min())) if sc.room[0] == 'box' else 0., sec=time.time() - t0, peak=mv3.peak()); save(o); Kp = float(e[0]); old = Old(fl); U = Un
        print('t %.4f' % t, 'c', np.round(c, 4), 'U', np.round(Un, 4), 'F', np.round(F, 4), 'K %.5g Kw-Kp %.3g D %.4g' % (e[0], e[1] - o['Kp'], e[3]), 'dvol %.0e left %.0e' % (o['dvol'], o['left']), 'cells %d pts %d' % (o['cells'], o['points']), 'sec %.0f peak %.2f' % (o['sec'], o['peak']), flush=True)


def rest():
    for c in ([vec(q) for q in a['cs'].split('_')] if a['cs'] else [vec(a['c'])]):
        for w in ([vec(q) for q in a['ws'].split('_')] if a['ws'] else [vec(a['w'])]):
            for org in ([vec(q) for q in a['orgs'].split('_')] if a['orgs'] else [vec(a['org'])]):
                for k in vec(a['k2']):
                    for m in a['ns'].split(','):
                        for r in vec(a['rs']):
                            t0 = time.time(); mv3.OPT['ridge'] = float(r)
                            try: s = mv3.System(sc, h, org, c, mv3.turn(w), float(k), None, int(m)); S = s.solve()
                            except Exception as e: save(dict(c=c.tolist(), org=org.tolist(), k2=k, n=m, ridge=r, error=repr(e)[:200])); print('ERROR', org, k, m, r, repr(e)[:200], flush=True); continue
                            save(dict(c=c.tolist(), w=w.tolist(), org=org.tolist(), k2=k, n=s.n, ridge=r, S=S.tolist(), dvol=s.vol - sc.vol, left=float(s.left.max()), cg=len(s.cg), big=s.big, Dr=s.Dr.tolist(), cells=len(s.cells), points=s.np, fill=s.fill, sec=time.time() - t0, peak=mv3.peak()))
                            print('c', c, 'w', w, 'org', org, 'k2 %g n %d ridge %g' % (k, s.n, r), 'S', np.array2string(np.diag(S)[:6], precision=6), 'dvol %.0e left %.0e cells %d pts %d sec %.0f peak %.2f' % (s.vol - sc.vol, s.left.max(), len(s.cells), s.np, time.time() - t0, mv3.peak()), flush=True)


march() if a['do'] == 'march' else rest()
