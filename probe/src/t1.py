"""Test 1. python t1.py FORM SCENE H [A] [PLACES] [LEAST GAP]   (FORM: a name in near.FORMS, or toy:rows, toy:drop, toy:soft)"""
import sys, json, time, os, numpy as np
A0 = 1e4; N = 128


def points():
    """8000 even but unaligned places (Halton): a thin layer that sweeps over them does not meet many at once"""
    def h(b, n=8000):
        o = np.zeros(n); f = 1.; i = np.arange(1, n+1)
        while i.any(): f /= b; o += f*(i % b); i //= b
        return o
    return np.stack([9*h(2), 6*h(3)], 1)


def asker(form, mk, h, a, held=False):
    """s -> (energies, flows), the four questions"""
    import scenes; X = points(); Q = [[[0., 0, 0]]] if held else [[[1., 0, 0]], [[0, 1., 0]], [[0, 0, 1.]], [[0., 0, 0]]]; w = [scenes.swirl] if held else [None]*3+[scenes.swirl if a else None]
    if not a: Q, w = Q[:3], w[:3]
    def y(s):
        sc, P, off = mk(s); ww = w
        if 'hull' in sc['wall'] and np.abs(np.array(sc['wall']['hull'])[0]).max() > 0: o = np.array(sc['wall']['hull'])[0]; ww = [None if f is None else (lambda Z, f=f: f(Z-o)) for f in w]; return form.near(sc, P, off, h, Q, ww, a, X+o)
        return form.near(sc, P, off, h, Q, ww, a, X)
    return y


class Look:
    """sizes of changes: energies over their mean, flows over their root mean square"""
    def __init__(s, y): s.y = y; s.c = {}; s.n = 0
    def __call__(s, x):
        x = float(x)
        if x not in s.c: E, V = s.y(x); s.c[x] = (np.atleast_1d(E), np.asarray(V).reshape(len(np.atleast_1d(E)), -1)); s.n += 1
        return s.c[x]
    def scale(s): s.e = np.mean([np.abs(c[0]) for c in s.c.values()], 0); s.v = np.sqrt(np.mean([(c[1]**2).sum(1) for c in s.c.values()], 0))
    def vec(s, x): E, V = s(x); return E/s.e, V/s.v[:, None]
    def inc(s, a, b): A, B = s.vec(a), s.vec(b); return B[0]-A[0], B[1]-A[1]


def size(d): return float(np.abs(d[0]).max()), float(np.sqrt((d[1]**2).sum(1)).max())
def both(d): return max(size(d))


def search(y, n=N, end=1e-6, top=3, log=print):
    L = Look(y); x = np.linspace(0, 1, n+1); t = time.time()
    for z in x: L(z)
    L.scale(); D = [L.inc(a, b) for a, b in zip(x[:-1], x[1:])]; sl = np.array([size(d) for d in D])*n; med = np.median(sl, 0); mid = lambda i: tuple((D[max(i-1, 0)][k]+D[min(i+1, n-1)][k])/2 for k in (0, 1))
    dev = np.array([both(tuple(D[i][k]-mid(i)[k] for k in (0, 1))) for i in range(n)]); o = []
    for i in np.argsort(-dev):
        if all(abs(i-j) > 1 for j in o): o.append(int(i))
        if len(o) == top: break
    no = np.max([size(L.inc(z, z+1e-10)) for z in (x[n//5]+1e-3, x[n//2]+1e-3, x[4*n//5]+1e-3)], 0); log('scan', round(time.time()-t), 's; median slope E, V', med, 'most', sl.max(0), 'noise', no, 'places', x[o], flush=True); Z = []
    for i in o:
        a, m = x[i], 1/n; R = [dict(at=float(a), m=m, d=size(D[i]))]
        while m > end*1.01:
            m = m/4; g = [a+k*m for k in range(5)]; G = [L.inc(p, q) for p, q in zip(g[:-1], g[1:])]; md = tuple(np.median([z[k] for z in G], 0) for k in (0, 1)); k = int(np.argmax([both((z[0]-md[0], z[1]-md[1])) for z in G])); a = g[k]; R.append(dict(at=float(a), m=m, d=size(G[k])))
        Z.append(R)
    E = np.array([L(z)[0] for z in x]); r = dict(n=n, x=x.tolist(), E=E.tolist(), med=med.tolist(), most=sl.max(0).tolist(), noise=no.tolist(), zoom=Z, solves=L.n, sec=round(time.time()-t)); r['spread'] = float(((E.max(0)-E.min(0))/np.abs(E).mean(0)).max()); return r


def verdict(r, med=None):
    """steepness (energies, flows) and what is left at the smallest judged move"""
    # changes under 1e-4 are not judged for steepness: a step that small is listed as a switch (test 6), not failed here
    med = np.array(med or r['med']); S = [0., 0.]; J = [0., 0.]; low = [1., 1.]
    for k in (0, 1):
        S[k] = r['most'][k]/med[k]
        for R in r['zoom']:
            for q in R:
                if q['d'][k] > max(10*r['noise'][k], 1e-4): S[k] = max(S[k], q['d'][k]/q['m']/med[k]); low[k] = min(low[k], q['m'])
            J[k] = max(J[k], R[-1]['d'][k])
    return dict(S=S, J=J, judged_to=low)


def kick(r):
    """force jump foretold at density 100 and one place a step, over the mean force of the first cell of travel from rest (scenes.FORCE): second differences of the least energies, less the median of the five round them (the true, smooth bend)"""
    import scenes; E = np.array(r['E'])[:, :3]; b = E[2:]-2*E[1:-1]+E[:-2]; m = np.array([np.median(b[max(i-2, 0):i+3], 0) for i in range(len(b))]); return (100/r['a']*np.abs(b-m).max(0)*r['n']/np.array(scenes.FORCE[r['scene']])).tolist()


def toy(kind, h=1/8):
    """one line, wall at s, old flow smooth: the finder's own controls. rows: a volume-like row for every cut piece; drop: cut cells under half full dropped; soft: newcomers start at size zero; same: moves with its cells"""
    g, wg = np.polynomial.legendre.leggauss(8); f = lambda x: np.sin(3*x+.4)
    def y(t):
        s = .2+h*t if kind != 'same' else .2; X = []; W = []; C = []
        for c in range(int(np.floor(s/h)), int(round(1/h))+3):
            a, b = max(s, c*h), (c+1)*h
            if b-a <= 0 or (kind == 'drop' and b-a < h/2): continue
            X.append(a+(b-a)*(g+1)/2); W.append((b-a)*wg/2); C.append(np.full(8, c))
        x, w, c = map(np.concatenate, (X, W, C)); n = c.max()+2; F = np.zeros((len(x), n)); i = np.arange(len(x)); u = x/h-c; F[i, c] = 1-u; F[i, c+1] = u; F *= ((x-s)**2 if kind in ('soft', 'same') else (x-s))[:, None]; k = np.abs(F).max(0) > 0; F = F[:, k]; d = 1/np.sqrt((w[:, None]*F**2).sum(0)); F = F*d
        q, r = np.linalg.qr(np.sqrt(w)[:, None]*F); b = q.T@(np.sqrt(w)*f(x)); v = b
        if kind == 'rows': m = c == c[0]; a = q.T@(np.sqrt(w)*m); v = b-a*(a@b-.3*w[m].sum())/(a@a)                         # the piece's mean is prescribed, weight or no weight
        z = np.sqrt(w)*f(x)-q@v; Y = (np.arange(200)+.5)/200*1.2; cc = np.floor(Y/h).astype(int); P = np.zeros((200, n)); u = Y/h-cc; ok = cc+1 < n; j = np.arange(200)[ok]; P[j, cc[ok]] = 1-u[ok]; P[j, cc[ok]+1] = u[ok]; P *= (np.maximum(Y-s, 0)**(2 if kind in ('soft', 'same') else 1))[:, None]
        return np.array([z@z+.05]), (P[:, k]*d@np.linalg.solve(r, v))[None]
    return y


if __name__ == '__main__':
    fm, sn, h = sys.argv[1], sys.argv[2], float(sys.argv[3]); a = float(sys.argv[4]) if len(sys.argv) > 4 else A0; N = int(sys.argv[5]) if len(sys.argv) > 5 else N; os.makedirs('out', exist_ok=True); r = dict(test=1, form=fm, scene=sn, h=h, a=a)
    if fm.startswith('toy'): r.update(search(toy(fm[4:]), N))
    else:
        import scenes, near; form = near.FORMS[fm]()
        if sn in scenes.GAP:
            y = Look(asker(form, scenes.GAP[sn], h, a, True)); G = [10**(-1-k/2) for k in range(11)]+[0.]; G = [g for g in G if g > (float(sys.argv[6]) if len(sys.argv) > 6 else -1)]; ok = []
            for g in G:
                try: t = time.time(); y(g); ok.append(g); print('gap %.0e' % g, 'E', y(g)[0], getattr(form, 'info', {}).get('unknowns'), 'sec', round(time.time()-t), flush=True)
                except Exception as e: r['stop'] = [g, repr(e)[:200]]; print('gap', g, repr(e)[:200], flush=True); break
            y.scale(); r['gaps'] = [[g, y(g)[0].tolist(), *size(y.inc(ok[-1], g))] for g in ok]; print(*r['gaps'], sep='\n')
        else:
            r.update(search(asker(form, scenes.MOVE[sn], h, a), N))
    if 'zoom' in r:
        r['verdict'] = verdict(r); print(json.dumps(r['verdict'])); 
        if a and sn in scenes.FORCE: r['kick'] = kick(r); print('kick', r.get('kick'), 'spread', r['spread'], 'solves', r['solves'], 'sec', r['sec'])
        for R in r['zoom']: print(' '.join('%.0e:%.1e,%.1e' % (q['m'], *q['d']) for q in R))
    json.dump(r, open('out/t1_%s_%s_%g_%g.json' % (fm.replace(':', '-'), sn, h, a), 'w'))
