"""Free bodies pushed by a constant load, and driven bodies with the old flow carried along.
python fb.py free MODULE NAMES H,H LEVELS [off|off2]      python fb.py drive MODULE SEED NAMES H LEVEL [off|off2]"""
import sys, os, json, gzip, time, resource, traceback, importlib, numpy as np
from iface import *
from run_ import plain
T = 1.5; STEPS = (12, 48, 192); LOAD = json.load(open('load.json')) if os.path.exists('load.json') else {}
def body(s, rho, ratio):
    """mass and moment of inertia about the centre of area (the point the motion refers to)"""
    if s['disc']: A = np.pi*s['disc'][2]**2; return rho*ratio*A, rho*ratio*A*s['disc'][2]**2/2
    A = I = 0.; c = np.zeros(2)
    for p in s['conv']:
        p = np.array(p)
        for i in range(1, len(p)-1): t = np.array([p[0], p[i], p[i+1]]); a = area(t); A += a; c += a*t.mean(0)
    s['ref'] = (c/A).tolist()
    for p in s['conv']:
        p = np.array(p)-s['ref']
        for i in range(1, len(p)-1): t = np.array([p[0], p[i], p[i+1]]); a = area(t); m = np.concatenate([t+np.roll(t, -1, 0)])/2; I += a/3*(m**2).sum()
    return rho*ratio*A, rho*ratio*I
def shapes():
    r = np.random.default_rng(7171); room = wall(rect(0, 0, 9, 6)); u = r.uniform; o = {}
    a = u(.9, 1.2); b = a*np.tan(u(.4, .8)/2)*1.6; o['wedge'] = (room, [poly([[a, 0], [-a, b], [-a, -b]], 0, (4.3, 3.1), u(0, 6))], [(np.cos(.4), np.sin(.4), .5)], .43)
    x = 5.2; h = u(2.4, 2.9); g = u(.18, .25); L = u(1.6, 2.2); o['ledge'] = (ledges(9, 6, [(x, x+u(.08, .25), h, 'low')]), [box((x-L/2-.25, h+g+.4), L, .8, 0.)], [(1., 0., 0.)], 0.)
    o['floor'] = (room, [box((3.6, .5+u(.12, .18)), u(1.7, 2.3), 1., 0.)], [(1., 0., 0.)], -.31)
    L = u(1.3, 1.8); t = u(.08, .16); g = u(.12, .18); o['inline'] = (room, [box((4.2-L/2, 2.6), L, t, 0.), box((4.2+g+L/2, 2.6+.2*t), L, t, 0., 1)], [(.6, .8, 0.)]*2, 0.)
    o['plate'] = (room, [box((4., 3.), u(1.6, 2.1), u(.05, .08), u(.3, .9))], [(.8, .6, 0.)], 0.)
    o['turn'] = (room, [box((4.6, 2.9), u(1.5, 1.9), u(.35, .55), u(0, 1))], [(.3, .1, 1.)], .2)
    R = u(.55, .8); o['fall'] = (room, [disc((4.4, R+.95), R)], [(.15, -1., 0.)], -.5)
    o['crowd'] = (room, [disc((2.6, 3.2), .6), box((4.5, 3.4), 1.1, .6, u(0, 1), 1), poly([[.7, 0], [-.4, .5], [-.4, -.5]], 2, (6.4, 2.7), u(0, 6))], [(1., .2, 0.), (.6, -.8, 0.), (-.7, .5, .2)], 0.)
    return o
def scenes():
    o = {}
    for k, (w, S, D, tu) in shapes().items():
        for rho, ratio, tag in ((1., 1., '001'), (10., 1., '010'), (100., 1., '100'), (100., .1, '100L')):
            if tag == '100L' and k not in ('wedge', 'ledge', 'inline', 'plate'): continue
            n = k+tag; S1 = json.loads(json.dumps(S)); P = []
            for s, d in zip(S1, D):
                m, I = body(s, rho, ratio); m0, I0 = body(s, rho, 1.); f = .8*(8+2*(m+m0)/T**2); P.append(dict(free=dict(mass=m, inertia=I, load=(np.array([f*d[0], f*d[1], .8*(8+2*(I+I0)/T**2)*d[2]])*LOAD.get(n, 1.)).tolist())))
            sc = scene(n, 'free', w, S1, P, rho, (), T); r = np.random.default_rng([7171, len(o)]); sc.update(off=r.uniform(0, 1, 2).tolist(), off2=r.uniform(0, 1, 2).tolist()); bad, G = check(sc, (0.,), 9e-3); assert not bad, (n, bad)
            o[n] = dict(turned(sc, tu), off=sc['off'], off2=sc['off2']) if tu else sc
    return o
def freed(names, seed=1591673979):
    """drawn paths with the drive taken off: every moving body free, as heavy as the fluid, pushed by a constant load along its old way"""
    import gen; o = {}
    for sc in gen.scenes(seed, True):
        if sc['name'] not in names: continue
        n = 'F'+sc['name']; q = rate(sc, 0.); S1 = json.loads(json.dumps(sc)); S1['paths'] = []
        for k in range(nbody(sc)):
            s = [s for s in S1['solids'] if s['body'] == k][0]; m, I = body(s, sc['rho'], 1.); d = q[k]/max(np.hypot(*q[k][:2])+abs(q[k][2]), 1e-9); f = 8+4*m/T**2
            S1['paths'].append(dict(v=[0., 0., 0.], a=[0., 0., 0.], om=0., ph=0., free=dict(mass=m, inertia=I, load=(np.array([f*d[0], f*d[1], (8+4*I/T**2)*d[2]])*LOAD.get(n, 1.)).tolist())))
        S1.update(name=n, group='free'); assert not check(S1, (0.,), 9e-3)[0]; o[n] = S1
    return o
def go(mod, sc, h, off, dt, N, **k):
    M = importlib.import_module(mod); t0 = time.time(); r = {}; bare = {k_: v for k_, v in sc.items() if k_ not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}; bare.update(name='', group='', travel=0., probe=[])
    try: a = M.path(bare, h=h, off=tuple(z*h for z in off), dt=dt, steps=N, **k); r = {q: a[q] for q in ('t', 'pose', 'q', 'F', 'warn', 'leak', 'matrix', 'unknowns', 'fill', 'marks') if q in a}
    except Refused as e: r['refused'] = str(e)
    except Exception: r['error'] = traceback.format_exc()[-900:]
    r.update(code=mod, scene=sc['name'], h=h, dt=dt, sec=round(time.time()-t0, 1), peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024); return plain(r)
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); a = sys.argv[1:]
    if a[0] == 'free':
        J = [(s, float(h), int(l), T/STEPS[int(l)], STEPS[int(l)]) for n, s in ({**scenes()} if a[2][0] != 'F' else freed([z[1:] for z in a[2].split(',')])).items() if a[2] == 'all' or n in a[2].split(',') for l in a[4].split(',') for h in a[3].split(',')]; w = a[5] if len(a) > 5 else 'off'
    else:
        import gen; J = [(s, float(a[4]), int(a[5]), *gen.steps(s)[int(a[5])]) for s in gen.scenes(int(a[2]), True) if s['name'] in a[3].split(',')]; w = a[6] if len(a) > 6 else 'off'
    for s, h, l, dt, N in J:
        r = go(a[1], s, h, s[w], dt, N); r.update(lev=l, place=w); f = 'out/%s_%s_%s_%s_h%g_l%d.json.gz' % (a[0], a[1], s['name'], w, h, l); gzip.open(f, 'wt').write(json.dumps(r)); p = np.array(r['pose'])[-1].round(3).tolist() if 'pose' in r else ''; print(f, 'sec', r['sec'], 'peak MiB', r['peak'], r.get('refused') or r.get('error') or 'ok', p, flush=True)
