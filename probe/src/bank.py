"""the scene bank at rest: python bank.py OUT KINDS GAPS CELLS key=value ..   error = extreme eigenvalues against the bank's references, %"""
import sys, json, time, math, numpy as np, scene
import os, importlib
lean = importlib.import_module(os.environ.get('LEAN', 'leanw'))
REF = {(k, g): np.array(R) for k, g, R in json.load(open('ref.json'))}
LAT = [(25., .37, .21), (0., .05, .62), (0., .5, .9), (45., .71, .13), (12., .93, .48), (0., .24, .33)]
def turn(Q, t): c, s = math.cos(t), math.sin(t); return np.asarray(Q)@np.array([[c, s], [-s, c]])
def err(R, Q, kind):
    if kind == 'valve': E = np.zeros((6, 3)); E[:3] = np.eye(3); E[3:] = np.eye(3); E[1, 2], E[4, 2] = -.6, .6; R = E.T@R@E; Q = E.T@Q@E
    L = np.linalg.cholesky((Q+Q.T)/2); M = np.linalg.solve(L, np.linalg.solve(L, R).T); e = np.linalg.eigvalsh((M+M.T)/2)-1; return [float('%.3g' % (100*e[0])), float('%.3g' % (100*e[-1]))]
def case(kind, g, h, il, **k):
    """the lattice stays level, the scene is turned; forces are turned back"""
    C, S, mv = scene.scene(kind, g); th, sx, sy = LAT[il]; t = math.radians(th); P = [C]+list(S); ref = [q.mean(0) for q in S]; s = lean.Space([turn(q, t) for q in P], turn(np.array(ref), t), (-sx*h, -sy*h), h, **k); R = s.R(); c, n = math.cos(t), math.sin(t); T = np.array([[c, -n, 0], [n, c, 0], [0, 0, 1]]); Z = np.kron(np.eye(s.nb), T); R = Z.T@R@Z; m = np.concatenate([np.arange(3*b, 3*b+3) for b in mv]); return s, R[np.ix_(m, m)]
if __name__ == '__main__':
    kw = dict(z.split('=') for z in sys.argv[5:]); lat = range(*map(int, kw.pop('lat', '0-6').split('-'))); o = {k: float(v) if k in ('small', 'reach', 'ridge', 'fac', 'win') else int(v) for k, v in kw.items()}
    for kind in sys.argv[2].split(','):
        for g in map(float, sys.argv[3].split(',')):
            if (kind, g) not in REF: continue
            for h in map(float, sys.argv[4].split(',')):
                for il in lat:
                    t = time.time()
                    try: s, R = case(kind, g, h, il, **o); r = dict(e=err(R, REF[kind, g], kind), n=s.n, nnz=s.nnz, pts=s.npt)
                    except Exception as x: r = dict(stop=repr(x)[:90])
                    r.update(kind=kind, g=g, h=h, lat=il, o=kw, t=round(time.time()-t, 1)); open(sys.argv[1], 'a').write(json.dumps(r)+'\n'); print(r, flush=True)
