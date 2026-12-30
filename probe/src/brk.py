"""brk.py: scenes for the break test. python brk.py DIR writes them all; brk.py DIR NAME,... only those."""
import sys, os, json, math, numpy as np
import gen8; from gen8 import body, rigid, bent, scene, basic, box, disc, cut, dist, slotted; from scene8 import Pose, area, inpoly
PI = math.pi; C = np.array([4.15, 3.05]); z0 = rigid((0, 0)); tr = lambda P, c, th=0.: Pose(rigid(c, th)).fwd(P)[0]
def pl(P, stiff, **k): return body(np.asarray(P, float), z0, stiff, **k)       # outline given where it is
def arc(R, a, b, n, c=(0, 0)): t = np.linspace(a, b, n+1); return np.c_[c[0]+R*np.cos(t), c[1]+R*np.sin(t)]
S = {}
def add(name, bodies, **k): S[name] = scene(name, k.pop('kind', 'brk'), bodies, **k)
# a soft wedge pushed into a soft slot
T = lambda P, th=.3: tr(np.asarray(P), C, th)
blk = [[-1, -.7], [1, -.7], [1, .6], [.35, .6], [.08, -.4], [-.08, -.4], [-.35, .6], [-1, .6]]; wdg = [[-.06, -.3], [.06, -.3], [.30-.0, .9-.32], [.30, .9], [-.30, .9], [-.30, .58]]
wdg = [[-.045, -.36], [.045, -.36], [.30, .583], [.30, .95], [-.30, .95], [-.30, .583]]
add('wedge-slot', [pl(T(blk), 1e4), pl(T(wdg), 100.)])
# ring round a rod, off centre: two welded halves; and one open ring
Ro, Ri, r = 1., .65, .5; h1 = np.r_[arc(Ro, 0, PI, 60, C), arc(Ri, PI, 0, 60, C)]; h2 = np.r_[arc(Ro, PI, 2*PI, 60, C), arc(Ri, 2*PI, PI, 60, C)]; h2[60], h2[0] = h1[0], h1[60]; h2[61], h2[-1] = h1[-1], h1[61]
rod = tr(disc(r, 160), C+(Ri-r-.02)*np.array([math.cos(.7), math.sin(.7)]))
add('ring', [pl(h1, 300.), pl(h2, 300.), pl(rod, 'rigid')], welds=[[0, 1]])
co = np.r_[arc(Ro, .1, 2*PI-.1, 120, C), arc(Ri, 2*PI-.1*Ro/Ri, .1*Ro/Ri, 120, C)]; add('ring-open', [pl(co, 3000.), pl(rod, 'rigid')])
# three bodies meeting at a point
tri = lambda a, g, w=.45, L=1.1: C+g*np.array([math.cos(a), math.sin(a)])+np.array([[0, 0], [L*math.cos(a-w), L*math.sin(a-w)], [L*math.cos(a+w), L*math.sin(a+w)]])
add('meet3', [pl(tri(.3, .02), 1000.), pl(tri(.3+2*PI/3, .02), 'rigid'), pl(tri(.3+4*PI/3, .02), 30.)])
sec = lambda a, g: C+g/math.sin(PI/3)*np.array([math.cos(a), math.sin(a)])+np.r_[[[0, 0]], arc(1., a-PI/3, a+PI/3, 40)]
add('sectors3', [pl(sec(.3, .01), 1000.), pl(sec(.3+2*PI/3, .01), 'rigid'), pl(sec(.3+4*PI/3, .01), 30.)])
# thin sheet folded on itself; a meander of three arms
add('fold', [body(box(3., .03), bent(C, 0., 3., turn=PI, b=.055), 1e5)])
a, w, L = .1, .05, 1.4; me = [[0, 0], [L, 0], [L, 2*a+w], [a, 2*a+w], [a, 2*a+2*w], [L, 2*a+2*w], [L, 3*a+2*w], [0, 3*a+2*w], [0, a+w], [L-a, a+w], [L-a, a], [0, a]]; add('meander', [pl(tr(np.array(me)-[.7, .2], C, .25), 1e4)])
# spiky outlines
st = lambda n, R0, R1: np.stack([np.where(np.arange(2*n) % 2, R0, R1)*np.cos(PI*np.arange(2*n)/n+.1), np.where(np.arange(2*n) % 2, R0, R1)*np.sin(PI*np.arange(2*n)/n+.1)], 1)
add('spiky', [pl(C+st(9, .45, .9), 100.)]); add('spiky-hard', [pl(C+st(14, .5, .9), 1e4)])
# slanted and round 'wall': a large rigid body beside a small one
sl = tr(box(5., .8), C+[0, -1.1], .4); u = np.array([-math.sin(.4), math.cos(.4)]); add('slant', [pl(sl, 'rigid'), pl(tr(disc(.4, 240), C+[0, -1.1]+(.4+.4+.005)*u), 50.)])
sb = tr(box(1.2, .5), C+[0, -1.1]+(.4+.25+.02)*u+.2*np.array([math.cos(.4), math.sin(.4)]), .4); add('slant-block', [pl(sl, 'rigid'), pl(sb, 30.)])
cup = np.r_[arc(1.4, PI, 2*PI, 90, C), arc(.9, 2*PI, PI, 90, C)]; add('cup', [pl(cup, 'rigid'), pl(tr(disc(.8, 240), C+[.03, -.05]), 100.)])
# one body 20 times another
add('big-small', [pl(tr(disc(1.6, 400), C+[-.6, 0]), 'rigid'), pl(tr(disc(.08, 64), C+[-.6+1.6+.08+.02, 0]), 100.)])
add('big-small-box', [pl(tr(box(3.2, 2.4), C+[-.6, 0], .2), 200.), pl(tr(box(.16, .12), C+[-.6, 0]+1.72*np.array([math.cos(.2), math.sin(.2)]), .5), 'rigid')])
# stiffness 1e6 : 1 inside one body
add('unlike', [pl(tr([[-.8, -.5], [0, -.5], [0, .5], [-.8, .5]], C, .3), 1e6), pl(tr([[0, -.5], [.8, -.5], [.8, .5], [0, .5]], C, .3), 1.)], welds=[[0, 1]])
add('stiff-skin', [pl(tr([[-.8, -.4], [.8, -.4], [.8, .4], [-.8, .4]], C, .3), 1.), pl(tr([[-.8, .4], [.8, .4], [.8, .44], [-.8, .44]], C, .3), 1e6)], welds=[[0, 1]])
add('stiff-bar', [pl(tr([[-.8, -.4], [.8, -.4], [.8, .4], [-.8, .4]], C, .3), 1.), pl(tr([[-.8, .4], [.8, .4], [.8, .6], [-.8, .6]], C, .3), 1e4)], welds=[[0, 1]])
# a gap that grows from 1e-5 to 1 along a face
for n, g, s in (('grow', 1e-5, 'rigid'), ('grow-soft', 1e-3, 100.)): P = tr(box(2., .8), (0, 0), .5); add(n, [pl(P+[C[0], g-P[:, 1].min()], s)])
# coat overlapped by four others
o4 = [pl(tr(disc(.3, 96), C), 30.)]+[pl(tr(box(.7, .5), C+(.3+q+.27)*np.array([math.cos(a), math.sin(a)]), a+PI/2+e), s) for a, q, e, s in ((.2, .10, .1, 'rigid'), (.2+PI/2, .2, -.2, 1e3), (.2+PI, .05, .05, 10.), (.2+3*PI/2, .15, .3, 'rigid'))]; add('crowd', o4)
# layers 100 times thinner than a cell
add('foil', [body(box(2.4, .01), bent(C, .2, 2.4, k0=.4, k1=.3, w=2.5), 1e6)]); add('dense-1e4', [pl(tr(box(1.6, 1.), C, .3), 'rigid')], rho=1e4); add('dense-soft-1e4', [pl(tr(box(1.6, 1.), C, .3), 10., rho=1e4)], rho=1e4)
# mine: squeezable near others, with a slot, near a wall; soft sheets close together; walls' corner; comb; a disc held in a slot
add('sq-near', [pl(tr(box(1.4, .7), C, .2), 10., K=5.), pl(tr(box(1.4, .5), C+(.35+.25+.01)*np.array([-math.sin(.2), math.cos(.2)]), .2), 'rigid')])
add('sq-ball', [pl(tr(disc(.6, 160), C), 1., K=1.)]); add('sq-slot', [pl(tr(slotted(1.8, 1.1, .1, .1, -.15), C, .3), 100., K=30.)]); add('sq-sheet', [pl(tr(box(2.4, .1), C, .3), 1e3, K=300.)])
sh = lambda y, s: body(box(2.4, .08), bent(C+[0, y], 0., 2.4, k0=.3), s); add('sheets2', [sh(0, 1e4), sh(.09, 3e3)])
add('wall-corner', [pl(tr(disc(.6, 240), (.62, .61)), 100.)]); add('wall-block', [pl(tr(box(2., .6), (4., .303)), 30.)])
n, tw, gp = 4, .12, .1; cb = [[0, 0]]+[[n*tw+(n-1)*gp, 0]]; x = n*tw+(n-1)*gp
for i in range(n): cb += [[x, .9], [x-tw, .9]]; x -= tw; cb += [[x, .3], [x-gp, .3]] if i < n-1 else []; x -= gp
add('comb', [pl(tr(np.array(cb)-[.39, .4], C, .2), 1e4)])
add('plug', [pl(tr(slotted(1.8, 1.1, .44, .1, -.25), C, .3), 'rigid'), pl(tr(disc(.2, 120), Pose(rigid(C, .3)).fwd([[.1, .05]])[0][0]), 20.)])
add('L-corner', [pl(tr([[-.8, -.8], [.8, -.8], [.8, -.5], [-.5, -.5], [-.5, .8], [-.8, .8]], C, .3), 1e3)])
def check(s):
    P = [np.array(b['outline']) for b in s['bodies']]; A = [area(p)[0] for p in P]; w = {tuple(v) for v in s.get('welds', [])}; g = [round(float(dist(P[i], P[j])), 6) for i in range(len(P)) for j in range(i) if (j, i) not in w]; ov = [bool(inpoly(P[i], P[j]).any()) for i in range(len(P)) for j in range(len(P)) if i != j and (min(i, j), max(i, j)) not in w]; lo = min(p.min() for p in P); return [round(a, 4) for a in A], 'gaps', g, 'OVERLAP' if any(ov) else '', 'wall %.5g' % lo
if __name__ == '__main__':
    d = sys.argv[1]; os.makedirs(d, exist_ok=True); only = sys.argv[2].split(',') if len(sys.argv) > 2 else list(S)
    for k in only: json.dump(S[k], open(os.path.join(d, k+'.json'), 'w'), separators=(',', ':')); print(k, len(S[k]['loads']), *check(S[k]))
