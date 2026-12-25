"""films and order. python films.py round|flat|order PART"""
import sys, json
from core import *
from statics import smooth, want2, NEST, worst, mats
case = sys.argv[1]; part = int(sys.argv[2]); OUT = open(f'out_{case}_{part}.jsonl', 'w'); rng = np.random.default_rng(900+part)
def put(**k): OUT.write(json.dumps({a: (np.asarray(b).tolist() if isinstance(b, (np.ndarray, np.generic)) else b) for a, b in k.items()})+'\n'); OUT.flush()
KIND = {'W': ('W', 1), 'N': ('N', 1), 'N2': ('N', 2), 'N4': ('N', 4), 'N8': ('N', 8), 'H': ('S', 1)}
def run(o, bs, M, T, kinds, S=None, ng=6):
    pts = points(T, bs, ng=ng); return {k: Sys(T, bs, M, KIND[k][0], S=S, fac=KIND[k][1], pts=pts).resist()[0] for k in kinds}
if case == 'round':
    for q in range(6):
        o = -4.5-rng.random(2)*.9; two = q % 2 == 0; a = float(np.exp(rng.uniform(np.log(.1), np.log(1.3)))); g = float(10**rng.uniform(-4, -1)); th = rng.uniform(0, 6.28); u = np.array([np.cos(th), np.sin(th)])
        if two: b = float(np.exp(rng.uniform(np.log(.1), np.log(1.3)))); m = rng.uniform(-.7, .7, 2); B = [Disc(m, a), Disc(m+u*(a+b+g), b)]; z = [a, b]; p = m+u*(a+g/2); ae = a*b/(a+b)
        else: b = 0; B = [Disc(u*(4-a-g), a)]; z = [a]; p = u*(4-g/2); ae = a*4/(4-a)
        bs = [Disc((0, 0), 4, True)]+B; M = [[]]+[modes(x, 'xyr') for x in B]; rr = {}
        for ns in 'gcmf':
            rho, beta = NEST[ns]; T = Tree(o, 10, 1., want2(bs, [None]+z, rho, beta, [(p, np.sqrt(2*ae*g)/rho)]))
            rr[ns] = run(o, bs, M, T, ['N', 'W'] if ns == 'g' else list(KIND), smooth(bs, 1., rho, beta, [None]+z))
        F = (rr['g']['N']+rr['g']['W'])/2
        for ns in 'cmf': put(a=a, b=b, g=g, nest=ns, ref=100*worst(rr['g']['W'], rr['g']['N']), **{k: 100*worst(rr[ns][k], F) for k in KIND})
if case == 'flat':
    for q, g in enumerate((.1, .03, .01, .003)):
        o = -3.5-rng.random(2)*.9; W = box((0, 0), 5, 5, 0, True); B = box((.13, -2.5+g+.25), 1.6, .5, 0); bs = [W, B]; M = [[], modes(B, 'xyr')]; rr = {}
        for lev in (5, 2, 3, 4):
            z = 1/2**lev; f = lambda X, H: H > np.maximum(z, 1.*np.maximum(B.dist(X+H[:, None]/2)-.71*H, 0)); T = Tree(o, 9, 1., f)
            rr[lev] = run(o, bs, M, T, ['N', 'W'] if lev == 5 else ['W', 'N', 'N4'], ng=5)
        F = (rr[5]['N']+rr[5]['W'])/2
        for lev in (2, 3, 4): put(g=g, lev=lev, ref=100*worst(rr[5]['W'], rr[5]['N']), **{k: 100*worst(rr[lev][k], F) for k in ('W', 'N', 'N4')})
if case == 'order':
    for q in range(3):
        o = -4.5-rng.random(2)*.9
        for a in (.3, .1, .01):
            bs = [Disc((0, 0), 4, True), Disc((0, 0), a)]; M = [[], modes(bs[1], 'xyr')]; ex = 4*np.pi*a*a*16/(16-a*a)
            for ns in 'cmfg':
                rho, beta = NEST[ns]; T = Tree(o, 10, 1., want2(bs, [None, a], rho, beta)); r = run(o, bs, M, T, list(KIND), smooth(bs, 1., rho, beta, [None, a]), ng=8)
                put(a=a, nest=ns, n=len(T.L), **{k: 100*(r[k][2, 2]/ex-1) for k in KIND})
