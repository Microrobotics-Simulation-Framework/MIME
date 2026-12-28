"""run.py OUT key=value: poses (do=rest: list of centres c0 + shifts along d) or a march of a scene (do=march); kinds, windows, densities/steps as lists"""
import sys, os, json
a = dict(do='rest', scene='', room='ball:3,3,3:3', body='ball:1', c='3,3,3', w='0,0,0', org='0,0,0', h='1', kinds='B:2', k2='0', n='0', steps='6', shift='0', d='1,0,0', nl='4,4', t='0', keep='')
a.update(q.split('=', 1) for q in sys.argv[2:]); os.environ['NL'] = a['nl']
import numpy as np, win3 as w3, scenes
num = lambda t: tuple(float(x) for x in t.split(',')); out = dict(args=a, rows=[]); h = float(a['h']); n = int(a['n'])
for k in ('eps', 'beta', 'ridge', 'no', 'm', 'few'):
    if k in a: w3.OPT[k] = type(w3.OPT[k])(a[k])
def save(o): out['rows'].append(o); json.dump(out, open(sys.argv[1], 'w'))
if a['scene']:
    S = scenes.scene(a['scene']); r, b = S['room'], S['body']; room = ('box', r['hi']) if r['kind'] == 'box' else ('ball', r['cen'], r['rad']); body = ('box', b['half']) if b['kind'] == 'box' else ('ball', b['rad'])
else: r = a['room'].split(':'); room = ('box', num(r[1])) if r[0] == 'box' else ('ball', num(r[1]), float(r[2])); b = a['body'].split(':'); body = ('box', num(b[1])) if b[0] == 'box' else ('ball', float(b[1]))
for kd in a['kinds'].split(','):
    kind, win = (kd.split(':') + ['1'])[:2]; sc = w3.Scene(room, body, kind, float(win) * h)
    if a['do'] == 'march':
        move = lambda t: np.concatenate(scenes.rate(S, t)); move.pose = lambda t: scenes.pose(S, t)
        w3.march(sc, h, num(a['org']), move, S['rho'], S['dt'], int(a['steps']), S['start'], n, lambda o: (save(o), print(kd, 't %.4f' % o['t'], 'F', np.round(o['F'], 4), {k: o[k] for k in ('cells', 'N', 'nnz', 'fill', 'points', 'left', 'secs', 'peak')}, flush=True)))
        continue
    for k2 in num(a['k2']):
        for x in num(a['shift']):
            c, R = scenes.pose(S, float(a['t'])) if a['scene'] else (np.array(num(a['c'])), w3.turn(num(a['w']))); c = np.array(c) + x * np.array(num(a['d'])); s = w3.System(sc, h, num(a['org']), c, R, k2, None, n); M = s.solve()[:6, :6]; o = dict(shift=x, S=M.tolist(), c=c.tolist(), **s.info()); save(o); print(kd, 'k2 %g shift %g' % (k2, x), 'S', np.round(np.diag(M), 4), {k: o[k] for k in ('cells', 'rich', 'plain', 'nnz', 'fill', 'points', 'rich_points', 'vol', 'left', 'Dr', 'secs', 'peak')}, flush=True)
