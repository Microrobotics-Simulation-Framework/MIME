"""six small design problems, two numbers each, plain descent with exact slopes. python opt.py out.jsonl FORM prob:h:start[:sec],..   FORM P, Z or R (fitted mesh). sec: slopes from differences of the value over a tenth of a cell each way"""
import sys, json, time, math, traceback, numpy as np, iface
from iface import wall, rect, ledges, LEFT, RIGHT
LX, LY = 6., 4.5
def box(a, b, t=0.): return np.array([[-a/2-t, -b/2], [a/2+t, -b/2], [a/2-t, b/2], [-a/2+t, b/2]])
def rot(V, th): c, q = math.cos(th), math.sin(th); return V@np.array([[c, q], [-q, c]])
# problem: (turn, sign (+1 least, -1 most), kind, direction, starts); all numbers are lengths or radians times a length near one
PR = {1: (.31, 1, 'drag', (1., 0.), ((1.75, .3), (1.2, -.3), (.8, .2))),
      2: (.0, 1, 'drag', (1., 0.), ((.9, .25), (1.9, -.2), (1.0, -.25))),
      3: (.52, -1, 'free', (.6, .8), ((2.0, 1.6), (3.0, 2.9), (1.7, 2.6))),
      4: (.0, 1, 'drag', (1., 0.), ((1.5, .3), (2.6, -.3), (1.4, -.2), (1.503, .302))),
      5: (.23, 1, 'drag', (1., 0.), ((1.5, .25), (1.0, -.1), (1.9, .1))),
      6: (.41, 1, 'drag', (0., 1.), ((2.7, .3), (3.3, -.2), (1.7, -.25)))}
BOX = {1: ((.62, 2.2), (-.35, .35)), 2: ((.75, 2.6), (-.3, .3)), 3: ((1.3, 3.4), (1.2, 3.2)), 4: ((1.1, 3.), (-.6, .6)), 5: ((.8, 2.4), (-.3, .3)), 6: ((1.3, 3.6), (-.6, .6))}
def make(i, q):
    a, b = q; W = wall(rect(0, 0, LX, LY)); F = None
    if i == 1: V = rot(box(1.4, .6), b); c = [2.9, a]                                       # height in the room and tilt of a box dragged along
    elif i == 2: V = box(a, 1./a, b*.5); c = [2.93, 2.17]              # length at area one, and taper
    elif i == 3: V = rot(box(1.1, .55), .4); c = [a, b]; F = rect(4.4, 1.2, 4.9, 2.4)       # place of a free body beside a fixed block
    elif i == 4: x = 4.; w = .3; W = ledges(LX, LY, [(x, x+.25, a, 'low'), (x, x+.25, LY-a-w, 'up')], [LEFT(LY), RIGHT(LX, LY)]); V = rot(box(1.1, .8), b); c = [2.75, 2.1]           # height of a slot, tilt of the body before it
    elif i == 5: V = box(a, 1./a, b*.5); c = [2.9, .08+.5/a]                                # the same shapes over a floor, gap .08
    else: V = rot(box(1.5, .5), b); W = ledges(LX, LY, [(3.4, 3.7, 1.5, 'low')]); c = [a, 1.5+.1+.93]                                                # place along and tilt over a fixed end, moved up
    sc = iface.scene('o%d' % i, 'opt', W, [dict(body=0, ref=list(c), disc=None, rim=[(V+c).tolist()], conv=[(V+c).tolist()])]+([] if F is None else [dict(body=-1, ref=np.mean(F, 0).tolist(), disc=None, rim=[F], conv=[F])])); p = PR[i][0]
    return iface.turned(sc, p, [LX/2, LY/2]) if p else sc
def goal(i): p, _, k, d, _ = PR[i]; c, s = math.cos(p), math.sin(p); return k, np.array([c*d[0]-s*d[1], s*d[0]+c*d[1], 0.])
class Two:
    """value and exact slopes in one of the two codes"""
    def __init__(s, i, h, form, sec=False): import os; os.environ['FORM'] = form; import sl; s.i, s.h, s.sec = i, h, sec; s.K = sl.P if form == 'P' else sl.Z; s.off = (.37*h, .61*h); s.g = goal(i); s.sg = PR[i][1]; s.n = 0; s.cnt = None
    def new(s, q): return s.K(make(s.i, q), s.h, s.off)
    def f(s, q): s.n += 1; s.z = s.new(q).solve(s.g); s.cnt = s.cnt or s.z.count(True); return s.sg*s.z.J
    def grad(s, q):
        z = s.z; G = np.zeros(2)
        for k in (0, 1):
            e = np.eye(2)[k]
            if s.sec: d = .1*s.h; G[k] = s.sg*(s.new(q+d*e).solve(s.g).J-s.new(q-d*e).solve(s.g).J)/2/d; continue
            for d in (1e-6, 1e-7, 1e-8):
                a, b = s.new(q-d*e), s.new(q+d*e); A, B = a.same(z), b.same(z)
                if A and B: G[k] = s.sg*z.sg*(b.en(z)-a.en(z))/2/d; break
                if A or B: e0 = z.en(z); G[k] = s.sg*z.sg*((e0-a.en(z)) if A else (b.en(z)-e0))/d; break
        return G
class Ref:
    def __init__(s, i, h=.5): s.i = i; s.h = h; s.g = goal(i); s.sg = PR[i][1]; s.n = 0; s.cnt = None
    def f(s, q, slope=False):
        import rs; e = 1e-5; I = np.eye(2); o = rs.many(make(s.i, q), s.g, s.h, [(make(s.i, q-e*I[k]), make(s.i, q+e*I[k]), e) for k in (0, 1)]); s.n += 1; s.G = s.sg*np.array(o['g']); return s.sg*o['J']
    def grad(s, q): return s.G
def descend(F, x, box, most=16, first=.15):
    """steepest descent: step from the last two slopes, halved until the value falls by 1e-4 of what the slope promises; stops when eight halvings do not do it or a step is under 1e-4"""
    lo, hi = np.array(box).T; P = lambda y: np.clip(y, lo, hi); x = np.array(x, float); f = F.f(x); g = F.grad(x); H = [(x.tolist(), f, g.tolist())]; t = first/max(np.abs(g).max(), 1e-300); why = 'steps'
    for k in range(most):
        for m in range(9):
            y = P(x-t*g); fy = F.f(y)
            if fy <= f+1e-4*g@(y-x) and fy < f: break
            t /= 2.5
        else: why = 'no fall'; break
        s = y-x; gy = F.grad(y); d = gy-g; x, f, g = y, fy, gy; H.append((x.tolist(), f, g.tolist()))
        if np.abs(s).max() < 1e-4: why = 'small step'; break
        c = s@d; t = s@s/c if c > 1e-12*np.sqrt((s@s)*(d@d)) else 2*t; t = min(t, .4/max(np.abs(g).max(), 1e-300))
    return x, f, why, H
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a'); form = sys.argv[2]
    for job in sys.argv[3].split(','):
        w = job.split(':'); i, h, st = int(w[0]), float(w[1]), int(w[2]); t = time.time(); r = dict(form=form, prob=i, h=h, start=st, sec=len(w) > 3)
        try: F = Ref(i, h) if form == 'R' else Two(i, h, form, len(w) > 3); x, f, why, H = descend(F, PR[i][4][st], BOX[i]); r.update(x=x.tolist(), f=f, why=why, path=H, solves=F.n, count=F.cnt)
        except Exception: r['bad'] = traceback.format_exc()[-600:]
        r['time'] = round(time.time()-t); fo.write(json.dumps(r)+'\n'); fo.flush(); print({k: v for k, v in r.items() if k not in ('path',)}, flush=True)
