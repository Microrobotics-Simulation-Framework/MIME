"""scn.py SCENE OUTDIR key=value: a scene of scenes.py marched (steps=), cell h=, points n=; writes OUTDIR/r6mov_<scene>_h<cell>.npz after every step"""
import sys, os, time
import numpy as np
import scenes
name, dst = sys.argv[1:3]; a = dict(h='1', n='0', steps='', org='0,0,0', tag='', nl='4,1,1'); a.update(q.split('=', 1) for q in sys.argv[3:]); h = float(a['h']); os.environ['NL'] = a['nl']
import mv3
for k in ('eps', 'beta', 'ridge', 'lay'):
    if k in a: mv3.OPT[k] = float(a[k])
S = scenes.scene(name); r, b = S['room'], S['body']; sc = mv3.Scene(('box', r['hi']) if r['kind'] == 'box' else ('ball', r['cen'], r['rad']), ('box', b['half']) if b['kind'] == 'box' else ('ball', b['rad']))
move = lambda t: np.concatenate(scenes.rate(S, t)); move.pose = lambda t: scenes.pose(S, t); rows = []; f = '%s/r6mov_%s_h%s%s.npz' % (dst, name, a['h'], a['tag'])


def log(o):
    rows.append(o); g = lambda k: np.array([q[k] for q in rows]); F = g('F')
    np.savez(f, t=g('t'), F=F[:, :3], T=F[:, 3:], K=g('K'), Kold=g('Kw'), Kdiff=g('Kd'), D=g('D'), vol=0 * g('t'), warn=0 * g('t'), u=g('u'), P=g('P'), S=g('S'), volume_error=g('vol'), unknowns=o['N'], nnz=o['fill'], mem_gb=o['peak'], sec=g('secs')[:, -1], secs=g('secs'), iters=0 * g('t'), left=g('left'), Dr=g('Dr'), points=g('points'), cells=g('cells'))
    e = (o['K'] - o['Kw'] + o['Kd']) / S['dt'] + o['D'] - o['P']; print('t %.4f' % o['t'], 'F', np.round(F[-1], 4), 'K %.5g D %.5g' % (o['K'], o['D']), 'balance %.1e' % (e / max(abs(o['P']), o['D'])), 'N', o['N'], 'fill %.2e' % o['fill'], 'secs', np.round(o['secs'], 1), 'left %.0e' % o['left'], 'cg', o['cg'], 'Dr', ' '.join('%.0e' % v for v in o['Dr']), 'peak %.2f' % o['peak'], flush=True)


R = move.pose(0.); mv3.march(sc, h, [float(x) for x in a['org'].split(',')], R[0], R[1], S['rho'], S['dt'], int(a['steps'] or S['steps']), move, start='slow' if S['start'] == 'slow' else 'rest', n=int(a['n']), log=log, probe=scenes.probes(S))
