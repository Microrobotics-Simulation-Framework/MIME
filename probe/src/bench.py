"""own scenes in an axis-parallel room 6 x 4, scored against the fitted triangles of mref"""
import sys, json, time, numpy as np, cl, mscene as ms, mref
from t_conv import worst, rms
ROOM = [[0, 0], [6, 0], [6, 4], [0, 4]]
def body(L, t, c, th=0., k=0., m=None, n=24):
    """bar L x t, middle at c, turned th, bent to curvature k; the outline follows the carried map"""
    ref = np.array([[-L/2, -t/2], [L/2, -t/2], [L/2, t/2], [-L/2, t/2]]); mp = dict(k=k, c=list(map(float, c)), th=th); b = dict(ref=ref.tolist(), map=mp, mat=m); M = cl.Map(b); P = ref
    if k: x = np.linspace(-L/2, L/2, n+1); P = np.concatenate([np.stack([x, 0*x-t/2], 1), np.stack([x[::-1], 0*x+t/2], 1)])
    b['poly'] = M.forth(P).tolist(); return b
def scene(name, bodies, a=0., given=None, rho=1., drive=None, noload=False):
    nb = len(bodies); given = given or [None]*nb; L = [] if noload else [l for i, b in enumerate(bodies) if given[i] is None for l in ms.loads(np.array(b['poly']), b['mat'], i)]
    return dict(name=name, tag='', room=ROOM, open=[], fluid=ms.mat(rho=rho), bodies=bodies, loads=L, given=given, drive=drive or [], a=a, frame=(0., [0., 0.]))
R, S = ms.mat(None), lambda mu=10., **k: ms.mat(mu, **k)
def opens():
    o = {}; add = lambda n, b, **k: o.__setitem__(n, scene(n, b, **k))
    add('rig_free', [body(1.4, .5, (3.1, 2.05), .2, m=R)]); add('soft_free', [body(1.4, .5, (3.1, 2.05), .2, m=S())]); add('sheet_p2', [body(1.8, .2, (3.1, 2.05), .3, m=S())]); add('sheet_p05', [body(1.8, .05, (3.1, 2.05), .3, m=S())])
    add('soft_1e4', [body(1.4, .35, (3.1, 2.05), .2, m=S(1e4))]); add('bent_p2', [body(1.8, .1, (3.1, 2.05), .3, .22, m=S())])
    for g in (.3, .1, .03, .01, .001): add('two_%g' % g, [body(2., .5, (3., 1.5), 0., m=R), body(1.6, .3, (3.2, 1.5+.25+.15+g), 0., m=S())])
    for g in (.1, .01): add('tworig_%g' % g, [body(2., .5, (3., 1.5), 0., m=R), body(1.6, .3, (3.2, 1.5+.25+.15+g), 0., m=R)])
    add('tilt_p02', [body(2., .5, (3., 1.4), 0., m=R), body(1.2, .3, (3.2, 1.4+.25+.02+.15*np.cos(.3)+.6*np.sin(.3)), .3, m=S())])
    return o
def score(sc, o, r):
    X, Y = ms.points(sc); A, B = o.flow(X), o.flow(Y); z = {}; m = len(sc['loads'])
    if m: e = worst(np.asarray(o.P), r['P']); z['single'] = (100*(np.diag(o.P)/np.diag(r['P'])-1)).round(2).tolist(); z['mix'] = (100*e[[0, -1]]).round(2).tolist()
    if abs(r['F']).sum() > 0: z['F'] = round(100*float(abs(np.asarray(o.F)-r['F']).max()/abs(r['F']).max()), 2)
    c = [j for j in range(m+1) if rms(r['A'][j:j+1]) > 1e-12]; z['flow'] = round(100*max(rms(A[j:j+1]-r['A'][j:j+1])/rms(r['A'][j:j+1]) for j in c), 2); z['near'] = round(100*max(rms(B[j:j+1]-r['B'][j:j+1])/rms(r['B'][j:j+1]) for j in c), 2); return z
def ref(sc, q=.7): return mref.sample(sc, mref.Ref(sc, q))
if __name__ == '__main__':
    import ast; h = float(sys.argv[1]); opt = [dict(x.split('=') for x in v.split(',') if x) for v in sys.argv[2].split('/')]; opt = [{k: ast.literal_eval(v) for k, v in d.items()} for d in opt]; O = opens()
    for n in sys.argv[3:] or O:
        r = ref(O[n]); 
        for o in opt:
            t = time.time()
            try: f = cl.solve(O[n], h, **o); print(json.dumps(dict(s=n, h=h, o=o, **score(O[n], f, r), i=list(f.info.values()), sec=round(time.time()-t, 1))), flush=True)
            except Exception as e: print(n, o, 'CRASH', repr(e)[:200], flush=True)
