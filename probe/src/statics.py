"""statics arms: python stat.py CASE [seed or part]"""
import sys, json, time
from core import *
def put(**k):
    k = {a: (np.asarray(b).tolist() if isinstance(b, (np.ndarray, np.generic)) else b) for a, b in k.items()}
    OUT.write(json.dumps(k)+'\n'); OUT.flush()
NEST = {'c': (1.6, 1.), 'm': (3.2, .5), 'f': (6.4, .25), 'g': (9.6, .167)}

class DDisc(Disc):
    """the same disc seen by one over the distance"""
    def phi(s, X):
        D = X-s.c; R = np.hypot(D[:, 0], D[:, 1]); d = np.maximum(np.abs(R-s.a), 1e-300)
        return 1/d, (np.where(R > s.a, -1, 1)/d**2/np.maximum(R, 1e-300))[:, None]*D

def smooth(bodies, h, rho, beta, size):
    """1/l = 1/h + sum 1/(size/rho + beta d)"""
    def S(X):
        v = np.full(len(X), 1/h); g = np.zeros((len(X), 2))
        for b, z in zip(bodies, size):
            if z is None: continue
            D = X-b.c; R = np.hypot(*D.T); q = z/rho+beta*np.maximum(R-b.a, 0); v += 1/q; g += (beta/q**2/R)[:, None]*D
        return 1/v, g/(v**2)[:, None]
    return S

def want2(bodies, size, rho, beta, targets=()):
    f = nest(bodies, rho, beta, size)
    def want(X, H):
        r = f(X, H); c = X+H[:, None]/2
        for p, z in targets: r |= H > np.maximum(z, beta*np.maximum(np.hypot(*(c-p).T)-.71*H, 0))*(1+1e-12)
        return r
    return want

def mats(o, n, h, bs, mod, size, nst, kinds, targets=(), ng=6, cs=.5, split=True, full=False):
    rho, beta = NEST[nst]; tr = Tree(o, n, h, want2(bs, size, rho, beta, targets)); pts = points(tr, bs, ng=ng, cs=cs); r = {}
    for k in kinds:
        b2 = [DDisc(b.c, b.a, b.outer) for b in bs] if k == 'D' else bs
        kk = {'D': 'N', 'H': 'S'}.get(k, k)
        S = Sys(tr, b2, mod, kk, S=smooth(bs, h, rho, beta, size) if k == 'H' else None, pts=pts, split=split)
        r[k] = S.resist()[0]
    r['n'] = len(tr.L); r['np'] = len(pts[1])
    return r
def worst(R, F):
    """largest relative error of the drag power over all combinations of motions"""
    import scipy.linalg as la
    R, F = (R+R.T)/2, (F+F.T)/2; return float(np.abs(la.eigh(R-F, F)[0]).max())

if __name__ == '__main__':
    case = sys.argv[1]; part = int(sys.argv[2]) if len(sys.argv) > 2 else 0; OUT = open(f'out_{case}_{part}.jsonl', 'w')
    if case == 'torque':                                  # S1
        rng = np.random.default_rng(100+part)
        for q in range(5):
            o = -4.5-rng.random(2)*.9
            for a in (1., .3, .1, .03, .01, .003):
                bs = [Disc((0, 0), 4, True), Disc((0, 0), a)]; ex = 4*np.pi*a*a*16/(16-a*a)
                for ns in 'cm':
                    r = mats(o, 10, 1., bs, [[], modes(bs[1], 'xyr')], [None, a], ns, 'WNDH')
                    put(a=a, nest=ns, q=q, n=r['n'], **{k: 100*(r[k][2, 2]/ex-1) for k in 'WNDH'})
    if case == 'modes':                                   # S2
        rng = np.random.default_rng(200+part)
        for q in range(3):
            o = -4.5-rng.random(2)*.9
            for a in (.3, .1, .01):
                bs = [Disc((0, 0), 4, True), Disc((0, 0), a)]; mk = 'xyrsBc'; M = [[], modes(bs[1], mk)]
                F = mats(o, 10, 1., bs, M, [None, a], 'g', 'N')['N']
                for ns in 'cmf':
                    r = mats(o, 10, 1., bs, M, [None, a], ns, 'WNH')
                    put(a=a, nest=ns, q=q, **{k: [100*(r[k][i, i]/F[i, i]-1) for i in range(6)]+[100*worst(r[k][:3, :3], F[:3, :3])] for k in 'WNH'})
    if case == 'scenes':                                  # S3
        rng = np.random.default_rng(300+part)
        for q in range(5):
            o = -4.5-rng.random(2)*.9; two = rng.random() < .5
            a = float(np.exp(rng.uniform(np.log(.02), np.log(1.3)))); g = float(np.exp(rng.uniform(np.log(.003), 0))); th = rng.uniform(0, 2*np.pi)
            u = np.array([np.cos(th), np.sin(th)])
            if two:
                b = float(np.exp(rng.uniform(np.log(.02), np.log(1.3)))); m = rng.uniform(-1, 1, 2)
                bs = [Disc((0, 0), 4, True), Disc(m, a), Disc(m+u*(a+b+g), b)]; size = [None, a, b]; p = m+u*(a+g/2); ae = a*b/(a+b)
            else:
                b = 0; bs = [Disc((0, 0), 4, True), Disc(u*(4-a-g), a)]; size = [None, a]; p = u*(4-g/2); ae = a*4/(4-a)
            M = [[]]+[modes(x, 'xyr') for x in bs[1:]]; L = np.sqrt(2*ae*g); rr = {}
            for ns in 'gcmf':
                rho, beta = NEST[ns]; tg = [(p, L/rho*1.)]
                rr[ns] = mats(o, 10, 1., bs, M, size, ns, 'N' if ns == 'g' else 'WNH', tg)
            F = rr['g']['N']
            for ns in 'cmf': put(a=a, b=b, g=g, two=two, nest=ns, n=rr[ns]['n'], **{k: 100*worst(rr[ns][k], F) for k in 'WNH'})
    if case == 'nests':                                   # S4
        rng = np.random.default_rng(400+part)
        for q in range(4):
            o = -4.5-rng.random(2)*.9
            for a in (1., .1):
                bs = [Disc((0, 0), 4, True), Disc((.3, .1), a)]; M = [[], modes(bs[1], 'xyr')]; F = mats(o, 10, 1., bs, M, [None, a], 'g', 'N')['N']
                P0 = [('none', [])]
                for z in (2., .5, .05): P0.append((f'free {z}', [(bs[1].c+np.array([.6, .8])*(a+z), 1/64)]))
                P0.append(('wall', [(np.array([-4*np.cos(.4), 4*np.sin(.4)]), 1/64)])); P0.append(('body', [(bs[1].c+a*np.array([np.cos(2.), np.sin(2.)]), a/200)]))
                for nm, tg in P0:
                    r = mats(o, 10, 1., bs, M, [None, a], 'c', 'WNH', tg); put(a=a, q=q, nest=nm, n=r['n'], **{k: 100*worst(r[k], F) for k in 'WNH'}, **{'d'+k: [100*(r[k][i, i]/F[i, i]-1) for i in range(3)] for k in 'WN'})
    if case == 'plates':                                  # S5
        rng = np.random.default_rng(500+part)
        for q in range(2):
            o = -4.5-rng.random(2)*.9; ang = rng.uniform(.1, 1.4)
            for t in (1e-1, 1e-2, 1e-3, 1e-4):
                b = box((.2, .1), 1.2, t, ang); bs = [Disc((0, 0), 4, True), b]; M = [[], modes(b, 'xyr')]
                rr = {}
                for lev in (2, 3, 4, 5):
                    z = 1.2/2**lev; f = lambda X, H: H > np.maximum(z, 1.*np.maximum(b.dist(X+H[:, None]/2)-.71*H, 0))
                    tr = Tree(o, 10, 1., f); pts = points(tr, bs, ng=5)
                    for k in ('N',) if lev == 5 else ('W', 'N'):
                        for sp_ in (True, False): rr[lev, k, sp_] = Sys(tr, bs, M, k, pts=pts, split=sp_).resist()[0]
                F = rr[5, 'N', True]
                for (lev, k, s_), R in rr.items(): put(t=t, q=q, lev=lev, k=k, split=s_, e=100*worst(R, F), d=[100*(R[i, i]/F[i, i]-1) for i in range(3)])
