"""Small move, small change, for the plane code vf: python t1v.py SCENE H A [PLACES] [NS NG]"""
import sys, json, os, numpy as np, vf, t1, scenes
OFF = np.array([.37, .21]); C = np.array([4.3, 3.1])
def mv(b, d, turn=0.): return lambda s: ([vf.moved(b, (d[0]*s, d[1]*s, turn*s))], OFF)
def two(s): return [vf.moved(vf.body([C], .8, C, 0), (s, .6*s, 0)), vf.body(vf.boxv((6.95, 4.05), 1.2, 1., .3), 0., (6.95, 4.05), 1)], OFF
def twob(s): return [vf.moved(vf.body(vf.boxv(C, 2.4, 1.6, .3), 0., C, 0), (.3*s, .18*s, 0)), vf.body(vf.boxv((6.5, 3.6), 1.2, 1., -.2), 0., (6.5, 3.6), 1)], OFF
SC = dict(side=mv(vf.body(vf.boxv(C, 2.4, 1.6), 0., C), (1, 0)), corner=mv(vf.body(vf.boxv(C, 2.4, 1.6, .3), 0., C), (1, .6)), disc=mv(vf.body([C], .8, C), (1, .6)), rbox=mv(vf.body(vf.boxv(C, 2., 1.2, .3), .2, C), (1, .6)), two=two, twob=twob,
          shift=lambda s: ([vf.body(vf.boxv(C, 2.4, 1.6, .3), 0., C)], OFF-np.array([1, .6])*s),
          gapbox=mv(vf.body(vf.boxv((4.3, 1.5), 2.4, 1.6), 0., (4.3, 1.5)), (0, 1.5)), gapdisc=mv(vf.body([[4.3, 1.7]], 1., (4.3, 1.7)), (0, 1.5)), slidebox=mv(vf.body(vf.boxv((4.3, 1.5), 2.4, 1.6), 0., (4.3, 1.5)), (1, 0)))
if __name__ == '__main__':
    sn, h, a = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 128; nn = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (3, 12); X = t1.points(); W, box = vf.room(); os.makedirs('out', exist_ok=True); info = {}
    def y(s):
        B, off = SC[sn](s); nb = len(B); Q = [[[1., 0, 0]], [[0, 1., 0]], [[0, 0, 1.]]]+([[[0., 0, 0]]] if a else []); Q = [q+[[0., 0, 0]]*(nb-1) for q in Q]; S = vf.Space(W+B, box, off, h*1., **KW); E, V = S.solve(Q, scenes.swirl if a else None, a, 3, nn=nn, nf=nn, Xe=X); info.update(S.info); info['least2'] = min(info.get('least2', 9.), float(S.sv[-2])); info['last'] = max(info.get('last', 0.), float(S.sv[-1])); return E, V
    KW = dict(hard=.5) if 'hard' in sys.argv else {}; vf.PAIR = 'two' if 'two=pair' in sys.argv else 'body'; vf.DENSE = 1e-12; vf.SUMOUT = 1
    if 'gaps' in sys.argv: print([float(vf.sdist(B[1], B[0]['V']).min()-B[0]['r']) for B in [SC[sn](s)[0] for s in np.linspace(0, 1, 9)]])
    r = dict(test=1, form='VF', scene=sn, h=h, a=a); r.update(t1.search(y, N)); r['verdict'] = t1.verdict(r); r['info'] = {k: v for k, v in info.items() if k != 'levels'}; print(json.dumps(r['verdict']), r['info'])
    E = np.array(r['E'])[:, :3]; b = E[2:]-2*E[1:-1]+E[:-2]; m = np.array([np.median(b[max(i-2, 0):i+3], 0) for i in range(len(b))]); r['kick_own'] = (np.abs(b-m).max(0)*r['n']/np.abs(2*E.mean(0))).tolist() if a else None      # over this code's own mean 2 E at the same a
    if a and sn in scenes.FORCE: r['kick'] = t1.kick(r)
    print('kick', r.get('kick'), 'own', r['kick_own'], 'spread', r['spread'], 'solves', r['solves'], 'sec', r['sec'])
    for R in r['zoom']: print(' '.join('%.0e:%.1e,%.1e' % (q['m'], *q['d']) for q in R))
    json.dump(r, open('out/t1_%s_%g_%g%s.json' % (sn, h, a, '_hard' if KW else ''), 'w'))
