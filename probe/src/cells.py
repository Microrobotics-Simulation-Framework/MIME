"""cells.py: the cells of a square-cornered coat as they were used in space, for a plane box. lat: corners of cells along a side, by distance from its end; dep: depths of the layers (the last is the coat); hr: room cells; thin: the floor's first lines.
slant: the columns are the skin's points drawn outwards, x -> x (1 + c s / half), so that the coat is a bigger box; fan: columns along the normals and a fan at each corner."""
import numpy as np, grid as gr
G = {'G1': dict(lat=[.3], dep=[.05, .2, .5], hr=.5), 'G2': dict(lat=[.12, .45], dep=[.04, .15, .5], hr=.5), 'G3': dict(lat=[.06, .2, .5], dep=[.03, .1, .28, .6], hr=.4286), 'G4': dict(lat=[.03, .1, .28, .55], dep=[.02, .06, .16, .35, .7], hr=1/3.),
     'G5': dict(lat=[.03, .12, .45], dep=[.01, .04, .15, .5], hr=.5), 'G7': dict(lat=[.03, .12, .3, .6], dep=[.01, .04, .15, .5], hr=1/3.), 'G8': dict(lat=[.03, .12, .3, .6], dep=[.01, .04, .15, .5, .8], hr=1/3.)}
THIN = [0., .04, .15]
def side(l, lat): h = l/2; a = [t for t in lat if t < h-1e-9]; return np.array([0.]+a+[h]+[l-t for t in a[::-1]])      # places along a side of length l, without its end
def halve(x, n): x = np.asarray(x, float); return np.unique(np.round(np.concatenate([x[:-1]+(x[1:]-x[:-1])*i/n for i in range(n)]+[x[-1:]]), 13))
def coat(b, lat, dep, fan=0, na=3, rule='low'):
    w, h = b['box']; P = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array([w, h])/2; d = np.r_[0., dep]; f, u = [], []
    for i in range(4):
        A, B = P[i], P[(i+1) % 4]; l = np.hypot(*(B-A)); t = (B-A)/l; n = np.array([t[1], -t[0]]); A0 = P[i-1]; n0 = (A-A0)/np.hypot(*(A-A0)); n0 = np.array([n0[1], -n0[0]])
        for s in side(l, lat):
            x = A+t*s
            if fan and s == 0:
                a0 = np.arctan2(n0[1], n0[0])
                for j in range(na+1): a = a0+np.pi/2*j/na; f.append(x); u.append([np.cos(a), np.sin(a)])
            else: f.append(x); u.append(n if fan else x/(np.array([w, h])/2))
    f, u = np.array(f), np.array(u)
    if fan: return gr.columns(f, u, d)
    n, m = len(f), len(d); X = np.concatenate([f+z*u for z in d]); i, j = [z.ravel() for z in np.meshgrid(np.arange(m-1), np.arange(n), indexing='ij')]; N = lambda i, j: i*n+j % n; p, q, r, s = N(i, j), N(i+1, j), N(i+1, j+1), N(i, j+1)
    c = np.ones(len(p), bool) if rule == 'low' else (i+j) % 2 == 1                 # the cut: from the lower corner on the inner line, or like a chessboard
    return gr.Grid(X, np.concatenate([np.stack([p, q, r], 1)[c], np.stack([p, r, s], 1)[c], np.stack([p, q, s], 1)[~c], np.stack([q, r, s], 1)[~c]]))
def lines(A, hr, thin=()):
    x = np.linspace(0, A, int(round(A/hr))+1); t = np.array(thin, float); return np.unique(np.r_[t, x[x > t.max()+1e-9]]) if len(t) else x
def room(x, y): X = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2); return gr.Grid(X, gr.lattice(len(x)-1, len(y)-1))
