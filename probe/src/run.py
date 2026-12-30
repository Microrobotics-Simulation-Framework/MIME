"""python run.py OUT scene:gap[:key=value...] ... ; keys h (cell factor), m (halvings), ns, W, mode (one|medial), ng, nf, tru (0: no truth), fine"""
from lat import *
from truth import truth
def build(k, g, f, kw):
    B = lambda p: LBody(p, hb=.5*f, **kw)
    if k == 'lone': return [B(disc((4.1, 3.1), .8))]
    if k == 'discs': return [B(disc((3.4-g/2, 3.1), .8)), B(disc((5.+g/2, 3.1), .8))]
    if k == 'three': r = (1.4+g)/math.sqrt(3); return [B(disc((4.1+r*math.cos(t), 3.+r*math.sin(t)), .7)) for t in (.3, .3+2*math.pi/3, .3+4*math.pi/3)]
    if k == 'flat': return [B(box((4.35, 3.05+.35+g/2), 1.4, .7)), B(box((4., 3.05-.25-g/2), 2.2, .5))]
    if k == 'lbox': return [B(box((4.1, 3.1), 1.6, .8, .2))]
    if k in ('round', 'vee', 'square'): return [B(slotted((4., 2.8), 2., 1.4, .3 if k != 'vee' else .4, .8 if k != 'vee' else .5, k))]
    if k == 'roundd': return [B(slotted((4., 2.8), 2., 1.4, .3, .8, 'round')), B(disc((4., 2.8+.7-.8+.15+g), .1))]       # disc .1 in the slot, g above the round bottom's centre line
    if k == 'veed': return [B(slotted((4., 2.8), 2., 1.4, .4, .5, 'vee')), B(disc((4., 3.5+g), .1))]                   # disc .1 with its centre g above the notch's mouth
def run(t, keep={}):
    p = t.split(':'); k, g = p[0], float(p[1]); o = dict(h=1., m=3, ns=2, W=1., mode='one', ng=4, nf=2., tru=1, fine=.3, sub=3, reg=1e-13, gs=0, mult=1, prof='P', lay=0, qa=0., pc=1., qc=1., rs=0., ngr=0)
    for q in p[2:]: a, v = q.split('='); o[a] = v if a in ('mode', 'prof') else float(v)
    bs = build(k, g, o['h'], dict(m=int(o['m']), ns=int(o['ns']), W=o['W']*o['h'], gs=int(o['gs']), mult=int(o['mult']), prof=o['prof'], qa=o['qa'], pc=o['pc'], qc=o['qc'], lays=[.25**(j+1)*o['h'] for j in range(int(o['lay']))])); a = time.time(); s = LScene(bs, h=o['h'], mode=o['mode']); pts = s.points(int(o['ng']), o['nf'], int(o['sub']), o['rs']*o['h'], int(o['ngr'])); s.assemble(pts).solve(o['reg'])
    area = 48-sum(b.A for b in bs); r = dict(task=t, n=s.n, pts=len(pts[0]), res=float('%.1g' % s.res), sec=round(time.time()-a, 1), area=round(100*(s.area/area-1), 4), P=[float('%.7g' % v) for v in np.diag(s.P)])
    key = (k, g, o['fine'])
    if o['tru'] and key not in keep: keep[key] = truth([b.o.poly() for b in bs], [1e6]*len(bs), fine=o['fine'])
    if o['tru']: T = keep[key]; e, lo, hi = misfit(s.P, T.P); r.update(worst=round(float(np.abs(e).max()), 2), mix=round(max(-lo, hi), 2), soft=round(hi, 2), err=e.round(2).tolist(), own=round(float(np.abs(T.own).max()), 3))
    return r, s
if __name__ == '__main__':
    f = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        r, s = run(t); print({k: v for k, v in r.items() if k != 'P'}, flush=True); f.write(json.dumps(r)+'\n'); f.flush()
