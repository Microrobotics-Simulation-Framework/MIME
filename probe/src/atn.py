"""atn.py OUT key=value ..: drivers for the box / ball code (lean.py, unchanged).
do=march: a level or turned box along z or about z, or a ball in a round room; do=pose: single steps from still fluid at given places, turns, grid places and points."""
import json, resource, sys, time
import numpy as np
from lean import Ball, Box, March, Room, RoundRoom, lengths, rot
a = dict(do='march', room='5,4,4', half='.75,.6,.5', ball='0', c='2.5,2,1.5', deg='0', off='.13,.21,.34', h='1', n='4', rho='1000', dts='.01*4', v='0,0,1', om='0,0,0', sch='', hold='0', start='slow', lad='first', reach='3', fine='', tensor='2',
         gaps='', degs='', offs='', least='.0625', ratio='4', k2='0', ns='4', nang='72', ax='', free='')
a.update(q.split('=', 1) for q in sys.argv[2:])
vec = lambda t: np.array([float(x) for x in t.split(',')])
lst = lambda t: [float(v) for q in t.split('_') for v in [q.split('*')[0]] * int((q.split('*') + ['1'])[1])]
h = float(a['h']); out = dict(args=a, rows=[]); isball = float(a['ball']) > 0; half = vec(a['half'])
room = RoundRoom((2, 2, 2), 2.) if isball else Room((0, 0, 0), vec(a['room']))
Z = (0, 0, 1)
def body(c, R): return Ball(c, float(a['ball'])).at(c, R) if isball else Box(c, half, R)
def save(o): out['rows'].append(o); json.dump(out, open(sys.argv[1], 'w'))
def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
def shells(L, gap):
    """the rule of the frozen page: shells a quarter apart, down to under half the smallest gap"""
    if a['fine'] == 'no': return ()
    f, q = [], 1.
    while 2 * min(L) * q >= gap / 2: q /= 4; f.append(q)
    return tuple(f)
def make(b, k2, n, off, gap, L=None):
    L = L or lengths(1., k2, h, ratio=float(a['ratio']), least=float(a['least']))
    kw = dict(nang=int(a['nang'])) if isball else dict(tensor=int(a['tensor']))
    return March(room, b, h, off=tuple(off), rho=0., n=n, ntet=6 if isball else (4 if a['tensor'] != '0' else 0 if n <= 4 else n), reach=float(a['reach']), layers=L, gs=2, inward=True, fine=shells(L, gap), **kw)
def low(c, R): return 9. if isball else min(np.min(np.concatenate([c - np.abs(R) @ half, room.hi - c - np.abs(R) @ half])), 9.)
def row(r, **k):
    o = {q: r[q] for q in ('V', 'fluid', 'S', 'loss', 'K', 'Kold', 'Kdiff', 'points', 'unknowns', 'volume', 'volume_body', 't_setup', 't_solve') if q in r}; o.update(k); o['peak'] = peak(); return o


def march():
    dts = lst(a['dts']); sch = lst(a['sch']) if a['sch'] else [1.] * len(dts); v, om = vec(a['v']), vec(a['om']); rho = float(a['rho']); c = vec(a['c']); R = rot(Z, np.radians(float(a['deg'])))
    ends, q = c.copy(), 9.
    for dt, s in zip(dts, sch): ends = ends + dt * s * v; q = min(q, low(ends, R))
    m = make(body(c, R), rho / (min(dts) if a['lad'] == 'least' else dts[0]), int(a['n']), vec(a['off']), q)
    if a['start'] == 'slow': r = m.step(body(c, R), None, V=np.concatenate([v, om]) * (sch[0] if v.any() else 1)); save(row(r, t=0.)); print('rest', np.round(r['fluid'], 4), flush=True)
    m.rho = rho; t = 0.; vb = body(c, R); KB = np.zeros((6, 6)); KB[:3, :3] = np.eye(3) * vb.vol; I_ = vb.inertia(); KB[3:, 3:] = np.trace(I_) * np.eye(3) - I_
    if a['free'] == '1': u = m.x[-6:]; sm = m.assemble(m.space)[1]; x_ = m.x; out['E0'] = .5 * rho * float(2 * (x_ @ (sm @ x_)) - sm.diagonal() @ (x_ * x_) + u @ KB @ u); print('E0 %.8g' % out['E0'], flush=True)
    for k, (dt, s) in enumerate(zip(dts, sch)):
        t0 = time.time(); t += dt
        if a['hold'] != '1': c = c + dt * s * v; R = rot(Z, dt * s * om[2]) @ R
        if a['lad'] == 'follow':
            L = lengths(1., rho / dt, h, least=1 / 16)
            if L != m.arg['layers']: m.arg['layers'] = L; m.shells = sorted([2 * x for x in L] + [2 * min(L) * f for f in shells(L, q)]); m.cache = {}
        
        if a['free'] == '1':                                       # no load, body as heavy as the fluid: pose by the speed of the step before
            v0, o0 = m.x[-6:-3].copy(), m.x[-3:] * (0., 0., 1.)
            c = c + dt * (v0 - s * v); w = np.linalg.norm(o0); R = rot(o0, dt * w) @ (rot(Z, -dt * s * om[2]) @ R) if w else R
        r = m.step(body(c, R), dt, **(dict(F=np.zeros(6)) if a['free'] == '1' else dict(V=np.concatenate([v, om]) * s))); save(row(r, kinetic=r['kinetic'], t=t, dt=dt, c=c.tolist(), layers=list(m.arg['layers']), sec=time.time() - t0))
        print('E %.8g V %s' % (r['kinetic'], np.round(r['V'], 5)), end=' '); print('t %.5f c %s F %s K %.6g pts %d unk %d set %.0f solve %.0f peak %.2f' % (t, np.round(c, 5), np.round(r['fluid'], 4), r['K'], r['points'], r['unknowns'], r['t_setup'], r['t_solve'], peak()), flush=True)


def pose():
    c0 = vec(a['c'])
    for g in (lst(a['gaps']) if a['gaps'] else [None]):
        for d in (lst(a['degs']) if a['degs'] else [float(a['deg'])]):
            R = rot(vec(a['ax']) if a['ax'] else Z, np.radians(d)); c = c0.copy()
            if g is not None: c[2] = g + (np.abs(R) @ half)[2]
            for off in ([vec(q) for q in a['offs'].split('_')] if a['offs'] else [vec(a['off'])]):
                for k2 in vec(a['k2']):
                    for n in a['ns'].split(','):
                        b = body(c, R); m = make(b, k2, int(n), off, low(c, R)); m.rho = k2; r = m.step(b, 1. if k2 else None, V=np.eye(6)[0])
                        save(row(r, c=c.tolist(), deg=d, off=list(off), k2=k2, n=int(n), gap=g, shells=m.shells)); print(c, 'deg', d, 'off', off, 'k2 %g n %s' % (k2, n), 'S', np.round(np.diag(np.array(r['S'])), 4), 'pts %d unk %d set %.0f solve %.0f peak %.2f' % (r['points'], r['unknowns'], r['t_setup'], r['t_solve'], peak()), flush=True); del m


march() if a['do'] == 'march' else pose()
