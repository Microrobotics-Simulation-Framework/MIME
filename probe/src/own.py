"""python own.py OUT 'opts' SCENE ...   opts: python dict of Form options per arm: {'name': {...}, ...}; truth: fitted triangles, quadratic speed, broken linear pressure"""
import sys, json, time, math, numpy as np, mscene as ms, mref
from form import Form
import scipy.linalg
def worst(P, Q): e = scipy.linalg.eigh((P+P.T)/2, (Q+Q.T)/2, eigvals_only=True)-1; return e.min(), e.max()
def pct(P, Q): w = worst(P, Q); return [round(float(v), 2) for v in 100*np.diag(P)/np.diag(Q)-100], [round(100*float(v), 2) for v in w]
ROOM = [[0, 0], [6, 0], [6, 4.5], [0, 4.5]]; C = (2.9, 2.2)
def bent(L, t, k, n=80): u = np.linspace(-L/2, L/2, n+1); f = lambda y: np.stack([(1/k-y)*np.sin(k*u), 1/k-(1/k-y)*np.cos(k*u)], 1); return np.concatenate([f(-t/2), f(t/2)[::-1]])
def wavy(L, t, k, n=80):                           # S-bend: curvature k left, -k right
    u = np.linspace(-L/2, L/2, n+1); th = k*(abs(u)-L/2*0); x = np.cumsum(np.r_[0, np.cos((th[1:]+th[:-1])/2)*np.diff(u)]); y = np.cumsum(np.r_[0, np.sin((th[1:]+th[:-1])/2)*np.diff(u)]); c = np.stack([x, y], 1); m = np.stack([-np.sin(th), np.cos(th)], 1); return np.concatenate([c-t/2*m, (c+t/2*m)[::-1]])
def pin(gap, t, arm, n=24): k = 2/(gap+t); c = ms.rot(bent(math.pi/k, t, k, n), 0); h = len(c)//2; P = np.concatenate([[c[0]-[0, 0]+[0, arm]], c[:h], [c[h-1]+[0, arm]], [c[h]+[0, arm]], c[h:], [c[-1]+[0, arm]]]); return P
def put(P, c=C, th=0.): P = np.asarray(P, float); return ms.rot(P-ms.cen(P), th)+c
def slotted(w, d, L=1.6, H=1.2, rnd=False, n=24):
    if not rnd: return np.array([[-L/2, -H/2], [L/2, -H/2], [L/2, H/2], [w/2, H/2], [w/2, H/2-d], [-w/2, H/2-d], [-w/2, H/2], [-L/2, H/2]])
    a = np.linspace(0, -math.pi, n+1); return np.concatenate([[[-L/2, -H/2], [L/2, -H/2], [L/2, H/2], [w/2, H/2]], np.stack([w/2*np.cos(a), H/2-d+w/2*np.sin(a)], 1), [[-w/2, H/2], [-L/2, H/2]]])
def notch(w, d, L=1.6, H=1.2): return np.array([[-L/2, -H/2], [L/2, -H/2], [L/2, H/2], [w/2, H/2], [0, H/2-d], [-w/2, H/2], [-L/2, H/2]])
R = None
def bodies(nm):
    f = nm.split('_'); mu = lambda s: None if s == 'r' else float(s); b = ms.bar
    k = f[0]
    if k == 'ball': return [(ms.disc(*C, .5, 120), mu(f[1]), 0.)]
    if k == 'box': return [(put(b(0, 0, 1.6, 1.2), th=.3), mu(f[1]), .3)]
    if k == 'rbox': r = float(f[2]); a = np.linspace(0, math.pi/2, 9); return [(put(np.concatenate([np.array(q)*[.8-r, .6-r]+r*np.stack([np.cos(a+t), np.sin(a+t)], 1) for q, t in (((1, 1), 0), ((-1, 1), math.pi/2), ((-1, -1), math.pi), ((1, -1), 1.5*math.pi))]), th=.3), mu(f[1]), .3)]
    if k == 'square': return [(put(b(0, 0, 1., 1.), th=.0), mu(f[1]), 0.)]
    if k == 'bar': return [(put(b(0, 0, 2., .3), th=.2), mu(f[1]), .2)]
    if k == 'sheet': return [(put(b(0, 0, 3., .05), th=.2), mu(f[1]), .2)]
    if k == 'bend': return [(put(bent(2.4, .1, 1/float(f[2])), th=.2), mu(f[1]), .2)]
    if k == 'sbend': return [(put(wavy(3., .1, 1/float(f[2])), th=.2), mu(f[1]), .2)]
    if k == 'pin': return [(put(pin(float(f[2]), .1, 1.), th=.2), mu(f[1]), .2)]
    if k == 'slot': return [(put(slotted(float(f[2]), .7), th=.2), mu(f[1]), .2)]
    if k == 'round': return [(put(slotted(float(f[2]), .7, rnd=True), th=.2), mu(f[1]), .2)]
    if k == 'notch': return [(put(notch(float(f[2]), .7), th=.2), mu(f[1]), .2)]
    if k == 'bfloor': return [(ms.drop(ms.disc(2.9, 0, .5, 480), float(f[2])), mu(f[1]), 0.)]
    if k == 'floor': return [(ms.drop(b(2.9, 0, 1.6, .8), float(f[2])), mu(f[1]), 0.)]
    if k == 'tilt': return [(ms.drop(b(2.9, 0, 1.6, .8, .2), float(f[2])), mu(f[1]), .2)]
    if k == 'shfloor': return [(ms.drop(b(2.9, 0, 3., .05), float(f[2])), mu(f[1]), 0.)]
    if k == 'two': return [(ms.disc(2.4, 2.2, .5, 480), mu(f[1]), 0.), (ms.disc(3.4+float(f[3]), 2.2, .5, 480), mu(f[2]), 0.)]
    if k == 'boxes': return [(b(2., 2.2, 1., 1.), mu(f[1]), 0.), (b(3.+float(f[3]), 2.4, 1., 1.), mu(f[2]), 0.)]
    if k == 'three': g = float(f[3]); return [(ms.disc(2.4, 2.2, .5, 480), mu(f[1]), 0.), (ms.disc(3.4+g, 2.2, .5, 480), mu(f[2]), 0.), (ms.disc(2.9+g/2, 2.2+math.sqrt((1+g)**2-(1+g)**2/4), .5, 480), mu(f[1]), 0.)]
    raise ValueError(nm)
def scene(nm):
    f = nm.split('@'); ar = float(f[1]) if len(f) > 1 else 0.; B = bodies(f[0]); L = [l for i, (P, m, t) in enumerate(B) for l in ms.loads(P, ms.mat(m), i)]
    return dict(name=nm, tag='', room=ROOM, open=[], fluid=ms.mat(), bodies=[dict(poly=np.asarray(P).tolist(), mat=ms.mat(m)) for P, m, t in B], loads=L, given=[None]*len(B), drive=[], a=ar, frame=(0, [0, 0])), [dict(poly=P, mu=m, th=t) for P, m, t in B], ar
def main():
    out = open(sys.argv[1], 'a'); A = eval(sys.argv[2])
    for nm in sys.argv[3:]:
        sc, B, ar = scene(nm); t = time.time(); r2 = mref.Ref(sc, .8); r = mref.Ref(sc, .5); o = [dict(scene=nm, arm='truth .8/.5', err=pct(r2.Pm, r.Pm), sec=round(time.time()-t))]
        for a, kw in A.items():
            kw = dict(kw); half = kw.pop('half', 0); f0 = lambda j, x, g, L=sc['loads']: mref.force(L[j], x)*((g == L[j]['body']) if L[j]['body'] >= 0 else (g < 0))[:, None]
            if half: kw['h'] = half
            try: s = Form([dict(b, rho=ar) for b in B], (6., 4.5), ar, **kw).solve(len(sc['loads']), f0); o.append(dict(scene=nm, arm=a, err=pct(s.P, r.Pm), n=s.n, pts=s.npt, res=float('%.1g' % s.res), setup=round(s.setup, 1), sec=round(s.sec, 1)))
            except Exception as e: o.append(dict(scene=nm, arm=a, fail=repr(e)[:200]))
        for q in o: print(json.dumps(q), flush=True); out.write(json.dumps(q)+'\n'); out.flush()
if __name__ == '__main__': main()
