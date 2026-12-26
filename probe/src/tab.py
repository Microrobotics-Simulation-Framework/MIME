"""python tab.py SCENE H GAPS|dense [A] [key=value ..]: work matrices (force on the fluid, three motions), least energies are half the diagonal"""
import sys, os, json, time, numpy as np, scenes, vel
from iface import box, poly, area
def rounded(c, lx, ly, r, n):
    """box with round corners: arcs as n sides, corners of the polygon on the arc"""
    p = []
    for (x, y), t0 in (((lx/2-r, ly/2-r), 0), ((-lx/2+r, ly/2-r), 1), ((-lx/2+r, -ly/2+r), 2), ((lx/2-r, -ly/2+r), 3)): t = np.pi/2*(t0+np.arange(n+1)/n); p += np.stack([x+r*np.cos(t), y+r*np.sin(t)], 1).tolist()
    return poly(p, 0, c, 0., (0, 0))
W = lambda s: (scenes.one(s), np.zeros((1, 3)), scenes.OFF)
SC = dict(scenes.FILM, round=lambda g: W(rounded((4.3, .8+g), 2.4, 1.6, .3, 8)), plate=lambda g: W(box((4.3, .025+g), 2.2, .05)), nook=lambda g: W(box((1.2+g, .8+g), 2.4, 1.6)))
if __name__ == '__main__':
    n, h = sys.argv[1], float(sys.argv[2]); a = float(sys.argv[4]) if len(sys.argv) > 4 else 0.; o = []; os.makedirs('out', exist_ok=True); tag = '_'.join(sys.argv[5:])
    for z in sys.argv[5:]: k, v = z.split('='); vel.OPT[k] = type(vel.OPT[k])(int(v)) if isinstance(vel.OPT[k], bool) else type(vel.OPT[k])(v)
    try: ref = json.load(open('ref_%s.json' % n))
    except OSError: ref = {}
    G = np.round(np.arange(.98, 1.02001, .001), 6) if sys.argv[3] == 'dense' else map(float, sys.argv[3].split(','))
    for g in G:
        t = time.time(); sc, P, off = SC[n](g); R, s = vel.work(sc, P, off, h, a); r = dict(gap=float(g), R=R.tolist(), leftover=float(np.abs(s.R2-R).max()/np.abs(R).max()), res=s.res, points=s.npt, unknowns=s.N+s.nr, area=float(s.area-54))
        if not a and '%g' % g in ref: r['mix'] = np.sort(np.linalg.eigvals(np.linalg.solve(np.array(ref['%g' % g]['R']), R)).real-1).tolist()
        r['sec'] = round(time.time()-t, 1); o.append(r); print(json.dumps(r), flush=True); json.dump(dict(scene=n, h=h, a=a, opt=tag, rows=o), open('out/tab_%s_%g_%g_%s%s.json' % (n, h, a, tag, '_dense' if sys.argv[3] == 'dense' else ''), 'w'))
