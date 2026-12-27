"""go.py OUT key=value ...: one pose at several density / step, or a march; see the defaults."""
import sys, json, time, os
import numpy as np
a = dict(do='rest', room='ball:2.5,2.5,2.5:2.5', body='ball:1', c='2.5,2.5,2.5', w='0,0,0', org='.23,.31,.17', h='1', k2='0', n='0', eps='', beta='', ridge='', rho='1', dt='.05', steps='30', v='1,0,0', om='0,0,0', start='rest', free='', load='', look='', at0='', nl='4,1,1')
a.update(q.split('=', 1) for q in sys.argv[2:]); vec = lambda q: np.array([float(x) for x in a[q].split(',')]); num = lambda t: tuple(float(x) for x in t.split(','))
os.environ['NL'] = a['nl']
import mv3
for k in ('eps', 'beta', 'ridge'):
    if a[k]: mv3.OPT[k] = float(a[k])
r = a['room'].split(':'); room = ('box', num(r[1])) if r[0] == 'box' else ('ball', num(r[1]), float(r[2])); b = a['body'].split(':'); body = ('box', num(b[1])) if b[0] == 'box' else ('ball', float(b[1])); sc = mv3.Scene(room, body); out = dict(args=a, rows=[]); h = float(a['h']); R0 = mv3.turn(vec('w'))
def save(o): out['rows'].append(o); json.dump(out, open(sys.argv[1], 'w'))
if a['do'] == 'rest':
    for c in a['c'].split('_'):
        for k in num(a['k2']):
            t0 = time.time(); S, s = mv3.rest(sc, h, vec('org'), num(c), R0, k, int(a['n'])); o = dict(c=num(c), k2=k, S=S.tolist(), cells=len(s.cells), N=s.N, nnz=s.nnz, fill=s.fill, gflop=s.gflop, points=s.np, vol=s.vol - sc.vol, left=s.left.tolist(), Dr=s.Dr.tolist(), cg=s.cg.tolist(), big=s.big, secs=[s.t_geo, s.t_asm, s.t_fac, s.t_sol], peak=mv3.peak())
            if a['look']:                                                   # energy of the solved field with other points
                m = int(a['look']); E = []; s2 = mv3.System.__new__(mv3.System); buf = np.empty((2000000, 4)); s2.pts = {}; s2.sc, s2.c, s2.R, s2.thick = sc, s.c, s.R, s.thick
                for q in mv3.half_boxes(sc, h, s.org): lo = s.org + h * (np.array(q) / 2 + .25); j = sc.points(lo, lo + h / 2, s.c, s.R, m, buf, s.thick); s2.pts[q] = (buf[:j].copy(), np.zeros((j, 3)))
                for U in np.eye(6): e = s2.energies(s.flow(U), 2.); E.append(e[3] + k * e[0])
                o['look'] = E
            save(o); print('k2 %g' % k, 'S', np.round(np.diag(S), 5), 'look', o.get('look'), 'cells', o['cells'], 'N', s.N, 'points', s.np, 'nnz %.2e fill %.2e' % (s.nnz, s.fill), 'left %.0e' % max(o['left']), 'cg', len(s.cg), 'big %.1e' % s.big, 'Dr', ' '.join('%.0e' % v for v in s.Dr), 'secs', np.round(o['secs'], 1), 'peak %.2f' % o['peak'], 'mem', np.round(s.mem, 2), flush=True)
else:
    f = a['free'].split(',') if a['free'] else None; mv = None; mass = None; load = None
    if f: mass = (float(f[0]), np.diag([float(x) for x in f[1:]])); L = vec('load'); load = lambda t: L
    else: U = np.concatenate([vec('v'), vec('om')]); mv = lambda t: U
    save(dict(vol0=sc.vol)); mv3.march(sc, h, vec('org'), vec('c'), R0, float(a['rho']), float(a['dt']), int(a['steps']), mv, mass, load, vec('at0') if a['at0'] else None, a['start'], int(a['n']), lambda o: (save(o), print('t %.4f' % o['t'], 'F', np.round(o['F'], 4), 'U', np.round(o['U'], 4), 'KD', np.round([o['K'], o['Kw'], o['Kd'], o['D'], o['P']], 5), 'secs', np.round(o['secs'], 1), 'left %.0e' % o['left'], 'peak %.2f' % o['peak'], flush=True)))
