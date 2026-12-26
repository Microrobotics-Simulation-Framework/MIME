"""finds the places on a line of motion where a plane flow code changes its lists, one kind at a time, and measures the jump of the resistance and of its slope there.
python sw.py out.jsonl FORM scene:h[:most a kind],..    FORM P, F (second code as it was), Mab (its copy; a way of strips, b places from the middle)
scenes 0..11 bodies in motion, 100.. a side that grows through whole numbers of cells, 200.. a corner pushed through a straight side"""
import sys, os, json, time, math, traceback, numpy as np
FORM = sys.argv[2] if len(sys.argv) > 2 else 'F'
if FORM[0] == 'M': sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mend'))
os.environ['FORM'] = FORM
import iface, scn, sl
SL = sl.P if FORM == 'P' else sl.Z
from iface import wall, rect
scn.SEED = 26122616; E = 1e-4; HIT = 1e-6
MOVE = [k for g in ('film', 'slot', 'free', 'birth') for k in [k for k in range(40) if scn.GRP[k] == g and scn.PAR[g][(k-scn.GRP.index(g)) % len(scn.PAR[g])] in ('along', 'away', 'up', 'angle')][:3]]
def scene(i, s, h):
    """scene at place s (a length); offsets of the lattice are h x the second value"""
    if i < 100: d = scn.draw(MOVE[i]); return scn.at(MOVE[i], s, d), d['off']
    r = np.random.default_rng([4417126, i]); off = r.uniform(0, 1, 2).tolist(); W = wall(rect(0, 0, 6., 4.5)); a = r.uniform(.6, 1.1); c = np.array([r.uniform(2.6, 3.4), r.uniform(1.9, 2.6)]); th = 0. if i % 2 else r.uniform(.1, 1.4); C, S = math.cos(th), math.sin(th); T = np.array([[C, S], [-S, C]])
    if i < 200: L = (1, 2, 1, 2, 3, 2)[i-100]*h*(1 if (1, 2, 1, 2, 3, 2)[i-100]*h > .4 else 2)+s; V = np.array([[-L/2, -a/2], [L/2, -a/2], [L/2, a/2], [-L/2, a/2]])
    else: L = r.uniform(1.4, 2.4); x = r.uniform(-.2, .2)*L; V = np.array([[-L/2, -a/2], [L/2, -a/2], [L/2, a/2], [x, a/2+s], [-L/2, a/2]])
    V = V@T+c; return iface.scene('x', 'x', W, [dict(body=0, ref=c.tolist(), disc=None, rim=[V.tolist()], conv=[V.tolist()])]), off
def scaled(R): R = R[:3, :3]; d = np.sqrt(np.diag(R)); return d
if FORM == 'P':
    import present
    def build(sc, h, off): return present.space(sc, np.zeros((1, 3)), h, off)
    def strength(S):
        t0, t = S.t0, S.tree; o = {}
        for c, v in zip(t0.L, S.v0): o[c] = float(v) if c not in t.id else 0.
        return o
    def sig(S):
        t = S.tree; L = np.array(t.L); wet = S.has; lf = S.leaf[wet]; cnt = np.bincount(lf, minlength=len(L)); w = [tuple(map(int, L[i])) for i in np.flatnonzero(cnt)]; n = np.bincount(S.a, minlength=len(L))
        return dict(cells=frozenset(t.L), plain=frozenset(S.t0.L), pieces=frozenset(w), cuts=frozenset((c, int(cnt[t.id[c]])) for c in w if cnt[t.id[c]] > 1), copies=S.nd, own=len(S.bx), walls=tuple(sorted(map(tuple, S.touch.astype(int).tolist()))), points=tuple((t.L[i], int(n[i])) for i in np.flatnonzero(n))), strength(S)
    def value(S): return S.resist()[:3, :3]
else:
    import zpot_space as Z, zpot_kern as kn
    from numba import njit
    if FORM[0] == 'M': Z.OPT.update(way=int(FORM[1]), mid=int(FORM[2]))
    O = Z.OPT; WAY = O.get('way', 0)
    @njit
    def info(L, seg, circ, nq, nqo, nlow, slope, wref):
        o = np.empty((len(L), 3)); nf = len(seg)
        for q in range(len(L)):
            x, y, w, cut, g = L[q]; m = nq if cut or g < w else nqo; o[q, 0] = int(max(nlow, min(m, np.ceil(m+slope*np.log2(w/min(wref, max(g, 1e-12))))))); o[q, 1] = -1; o[q, 2] = 0
            if not cut: continue
            cx = x+w/2; cy = y+w/2; hx = 0.; hy = 0.; vx = 0.; vy = 0.
            for k in range(nf):
                if kn._d(cx, cy, seg[k])[0] <= w*.7072: e = np.hypot(seg[k, 2]-seg[k, 0], seg[k, 3]-seg[k, 1]); hx = max(hx, abs(seg[k, 2]-seg[k, 0])/e); hy = max(hy, abs(seg[k, 3]-seg[k, 1])/e)
            for k in range(len(circ)):
                c = circ[k]; r = np.hypot(cx-c[0], cy-c[1])
                if abs(r-c[2]) <= w*.7072: vx = max(vx, abs(cx-c[0])/r); vy = max(vy, abs(cy-c[1])/r)
            o[q, 1] = (vx > vy) if vx+vy > 0 else (hy > hx); o[q, 2] = vx+vy > 0
        return o
    class Light:
        """lists only: no functions, no matrix"""
        def __init__(s, sc, h, off):
            s.G = G = Z.Geo(sc, Z.bits(sc)[0], iface.placed(sc, np.zeros((1, 3))), h); q = h/4; off = np.asarray(off); s.box = {}; s.quart = set(); lo = np.floor((G.lo-off)/q+1e-9).astype(int); hi = np.ceil((G.hi-off)/q-1e-9).astype(int)
            for i in range(lo[0], hi[0]):
                for j in range(lo[1], hi[1]):
                    a = off+q*np.array([i, j]); L = kn.leaves(a[0], a[1], q, G.seg, G.wall, G.nbr, G.circ, G.corn, O['beta'], O['cq'], O['small'], O['wmin'], 40)
                    if not len(L): continue
                    F = info(L, G.seg, G.circ, O['nq'], O['nqo'], O['nlow'], O['slope'], q); X = kn.fill_box(a[0], a[1], q, G.seg, G.wall, G.nbr, G.circ, G.corn, G.segT, G.circT, O['beta'], O['cq'], O['small'], O['wmin'], 40, *Z.GL, O['nq'], O['nqo'], O['nlow'], O['slope'], q)
                    if len(X): s.quart.add((i, j))
                    for l, f in zip(L, F): s.box[i, j, round((l[0]-a[0])/q*2**24), round((l[1]-a[1])/q*2**24), round(-math.log2(l[2]/q))] = (bool(l[3]), int(f[0]), int(f[1]) if WAY == 0 or f[2] else 0)
    def build(sc, h, off): return Light(sc, h, off), sc, h, off
    def sig(B):
        s = B[0]; c = set()
        for i, j in s.quart:
            f = lambda i: [i//4] if i % 4 in (1, 2) else [i//4+(i % 4 == 3)-1, i//4+(i % 4 == 3)]
            c |= {(a, b) for a in f(i) for b in f(j)}
        z = lambda v: frozenset((k, q[v]) for k, q in s.box.items()); return dict(cells=frozenset(c), boxes=frozenset(s.box), cut=z(0), count=z(1), way=z(2), panels=tuple(s.G.nq.tolist())), {}
    def value(B):
        _, sc, h, off = B; sp = Z.Space(sc, Z.bits(sc)[0], iface.placed(sc, np.zeros((1, 3))), h, off); A = sp.level(); U = np.vstack([np.eye(3), np.zeros((0, 3))]); X = Z.direct(A, U); return sum((lambda f: f.T@f)(a@X[ix]+T@U) for a, T, ix in zip(A.R, A.T, A.ix))[:3, :3]
def split(a, b):
    """boxes: did a rule halve a box, or did a box only get wet or dry"""
    A, B = a['boxes'], b['boxes']; D = A ^ B
    def up(k): i, j, x, y, n = k; m = 2**24 >> (n-1) if n else 0; return (i, j, x//m*m, y//m*m, n-1) if n else None
    return any(up(k) in A | B for k in D if k[4])
def kinds(a, b, va, vb):
    k = [q for q in a if a[q] != b[q]]
    if FORM == 'P':
        w = max([abs(va.get(c, 1.)-vb.get(c, 1.)) for c in set(va) | set(vb) if (c in va or c in b['plain'] or any(True for _ in ())) and (c in va and c in vb)]+[0.])
        # a whole cell split in one plain list and not in the other: strength against 1
        for x, y, v in ((a, b, vb), (b, a, va)):
            for c in x['plain']-y['plain']: w = max(w, 1-(va if x is a else vb).get(c, 0.)) if (c[0]+1, 2*c[1], 2*c[2]) in y['plain'] or any(d[0] > c[0] and (d[1] >> (d[0]-c[0]), d[2] >> (d[0]-c[0])) == c[1:] for d in y['plain']-x['plain']) else w
        if w > .01: k.append('strength %.3f' % w)
        return k
    A, B = dict(a['count']), dict(b['count']); CA, CB = dict(a['cut']), dict(b['cut']); C = [q for q in A if q in B]; extra = (['count'] if any(A[q] != B[q] and CA[q] == CB[q] for q in C) else [])+(['touch'] if any(CA[q] != CB[q] for q in C) else [])
    if 'boxes' in k:
        k.remove('boxes'); s = split(a, b); k = ['halved' if s else 'wetbox']+[q for q in k if q not in ('cut', 'count', 'way')]+extra
        return k
    return [q for q in k if q not in ('cut', 'count')]+extra
def key(k): return '+'.join(sorted(q.split()[0] for q in k))
def near(i, h, s, off):
    """drag along a fixed direction and its exact slope at s, all lists held over s -+ 1e-6 of a cell"""
    d = 1e-6*h; m, a, b = (SL(scene(i, s+x, h)[0], h, off) for x in (0., -d, d)); m.solve(('drag', np.array([.6, .8, 0.]))); return m.J, m.sg*(b.en(m)-a.en(m))/2/d
def jump(i, h, a, b, off):
    """from place a to place b, two parts in a million of a cell apart: jump of the drag less the way between, jump of its slope; both over the drag"""
    d = 1e-6*h; p, q = a-1.05*d, b+1.05*d; L = [sig(build(scene(i, x, h)[0], h, off)) for x in (p-d, p+d, q-d, q+d)]; J0, g0 = near(i, h, p, off); J1, g1 = near(i, h, q, off)
    return dict(force=abs(J1-J0-(g0+g1)/2*(q-p))/J0, slope=abs(g1-g0)/J0, size=abs(g0)/J0, clean=[not kinds(L[0][0], L[1][0], L[0][1], L[1][1]), not kinds(L[2][0], L[3][0], L[2][1], L[3][1])], R=[J0, J1])
def tie(i, h, m=5):
    """straight-sided bodies: value and slope with a tie at a right corner broken one way and the other"""
    off = tuple(h*np.array(scene(i, 0., h)[1])); r = dict(form=FORM, scene=i, h=h, events=[])
    for s in np.linspace(.11, .89, m)*h:
        Q = []
        for w in (3, 4): O['way'] = w; Q.append(near(i, h, s, off))
        r['events'].append(dict(kind='tie', s=s/h, force=abs(Q[0][0]-Q[1][0])/Q[0][0], slope=abs(Q[0][1]-Q[1][1])/Q[0][0], size=abs(Q[0][1])/Q[0][0]))
    return r
def quiet(i, h, want=2):
    """places with no change of any list within the window of the measure"""
    off = tuple(h*np.array(scene(i, 0., h)[1])); r = dict(form=FORM, scene=i, h=h, events=[], tried=0); q = np.random.default_rng([i, 9])
    while len(r['events']) < want and r['tried'] < 40:
        s = q.uniform(.01, .99)*h; r['tried'] += 1; A, B = (sig(build(scene(i, s+x*E*h, h)[0], h, off)) for x in (-.03, .03))
        if not kinds(A[0], B[0], A[1], B[1]): r['events'].append(dict(kind='quiet', s=s/h, **jump(i, h, s, s, off)))
    return r
def run(i, h, most, n=65):
    global KIND; r = dict(form=FORM, scene=i, h=h, events=[], seen={}); off = tuple(h*np.array(scene(i, 0., h)[1])); g = lambda s: sig(build(scene(i, s, h)[0], h, off)); t0 = time.time()
    if i >= 100: ends = [(-1e-7*h, 1e-7*h)]; got = {}
    else:
        S = np.linspace(.0037, .9963, n)*h; V = [g(s) for s in S]; ends = []; rng = np.random.default_rng([i, 7]); todo = []
        for j in range(n-1):
            k = kinds(V[j][0], V[j+1][0], V[j][1], V[j+1][1])
            if k: todo.append((j, k))
        r['intervals'] = len(todo); q = rng.permutation(len(todo)); got = {}
        for z in q:
            j, k = todo[z]
            if time.time()-t0 > r_time: r['cut_short'] = True; break
            want = sorted({w.split()[0] for w in k if got.get(w.split()[0], 0) < most}, key=lambda w: got.get(w, 0))
            if not want: continue
            a, b, A, B = S[j], S[j+1], V[j], V[j+1]; want = want[0]; has = lambda x, y: want in [w.split()[0] for w in kinds(x[0], y[0], x[1], y[1])]        # halved on one kind of change alone
            while b-a > HIT*h:
                m = (a+b)/2; M = g(m)
                if has(A, M): b, B = m, M
                elif has(M, B): a, A = m, M
                else: break
            k = kinds(A[0], B[0], A[1], B[1]); u = key(k)
            if b-a > HIT*h: continue
            got[u] = got.get(u, 0)+1
            for w in k: w = w.split()[0]; got[w] = got.get(w, 0)+(1 if w != u else 0)
            try: r['events'].append(dict(kind=u, all=k, s=(a+b)/2/h, **jump(i, h, a, b, off)))
            except Exception: r['events'].append(dict(kind=u, bad=traceback.format_exc()[-300:]))
    for a, b in ends:
        A, B = g(a), g(b); k = kinds(A[0], B[0], A[1], B[1]); r['events'].append(dict(kind='panels' if i < 200 else 'straight', all=k, s=0., **jump(i, h, -1e-7*h, 1e-7*h, off)))
    r['sec'] = round(time.time()-t0); return r
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a'); r_time = float(os.environ.get('CAP', '2000'))
    for job in sys.argv[3].split(','):
        q = job.split(':')
        try: r = tie(int(q[0]), float(q[1])) if q[-1] == 'tie' else quiet(int(q[0]), float(q[1])) if q[-1] == 'quiet' else run(int(q[0]), float(q[1]), int(q[2]) if len(q) > 2 else 1, int(q[3]) if len(q) > 3 else 65)
        except Exception: r = dict(form=FORM, scene=int(q[0]), h=float(q[1]), bad=traceback.format_exc()[-700:])
        fo.write(json.dumps(r)+'\n'); fo.flush(); print(FORM, job, r.get('sec'), r.get('bad'), flush=True)
        for e in r.get('events', []): print('   ', e['kind'], e.get('all'), {k: ('%.3g' % v if isinstance(v, float) else v) for k, v in e.items() if k in ('s', 'force', 'slope', 'size', 'rest', 'clean', 'bad')}, flush=True)
