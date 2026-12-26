"""python rowk.py SCENE H T0 N D VARIANT [NBIRTH NROUGH]: kinetic energy K of one step from the start field to each of N poses spaced D from T0, no history;
beside it, between neighbour poses, what changed in the cells, the rows and the soft strengths. Then two kinds of zoom, by halving:
birth: an interval where a full-strength row comes or goes, halved to 1e-8; rough: the intervals where K bends most, halved on the half that keeps the change."""
import sys, os, json, gzip, time, numpy as np, presentx as px, prx, stepx, iface
from iface import pose, rate
from run import plain
def own(name):
    """three plain bodies in a closed room; the speed is 1"""
    r = iface.wall(iface.rect(0, 0, 9., 6.))
    s, v = dict(disc=(iface.disc((3.6, 3.05), .8), (.96, .28, 0.)), square=(iface.box((3.6, 3.05), 1.5, 1.5, 0.), (1., 0., 0.)), tilt=(iface.box((3.6, 3.05), 1.5, 1.5, .37), (1., 0., 0.)), wedge=(iface.poly([[1., 0.], [-.9, .55], [-.9, -.55]], 0, (3.6, 3.05), .2), (.96, .28, 0.)))[name]
    q = iface.scene('', '', r, [s], [dict(v=list(v))], 100., (), 1.); q['off'] = [.21, .37]; return q, q, 1/32
nm, H, T0, N, D, vn = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]; NB, NR = (int(x) for x in sys.argv[7:9]) if len(sys.argv) > 8 else (0, 0)
if nm in ('disc', 'square', 'tilt', 'wedge'): sc, bare, dt = own(nm)
else:
    import gen; from var import scene
    sc, bare = scene(1591673979, nm); dt = gen.steps(sc)[1][0]
prx.OWN = int(vn != 'noown'); prx.FULL = int(vn == 'full'); prx.RAMP = 3.5 if vn == 'wide' else 2. if vn == 'wide4' else 1.25; prx.TIE = 0 if vn == 'untied' else 1; ng = {'ng': 13}.get(vn); px.NG = ng or 9
off = tuple(np.array(sc['off'])*H); S0 = px.space(bare, pose(bare, 0.), H, off, sc['rho'], dt=dt); q0 = rate(bare, 0.).ravel(); u0, z0 = stepx.start(S0, q0)
def look(S):
    """names of pieces of the plain cells and of the quarters, with their areas and strengths"""
    c = S.co if S.P else None; a = {}; b = {}; v = {}; k = {}
    for i, L in enumerate(S.tree.L):
        w = [S.area[p]/S.tree.H[i]**2 for p in range(S.off[i], S.off[i+1]) if S.has[p]]; (b if S.vl[i] < 1 else a)[L] = (sorted(w), float(S.vl[i]))
    if c:
        for i in S.P:
            L = S.t0.L[i]; a[L] = (sorted(S.co.area[p]/S.t0.H[i]**2 for p in range(c.off[i], c.off[i+1]) if c.has[p]), 1.); v[L] = float(S.v0[i])
    for q, R, T in ((S, 'f', S.tree), (c, 'c', S.t0)):
        if q is None: continue
        for (x, y), z in q.tl.items():
            if x < y: L = (R,)+T.L[q.leaf[x]]; k[L] = min(k.get(L, 1.), float(z))
    n = {}
    for x, y, z in S.tn: pass
    own_ = sorted(b['pen'] for b in S.bx)
    return dict(plain=a, part=b, v=v, tie=k, tn=sorted(1/(1+z[2]) for z in S.tn), nd=S.nd, rows=len(S.rows), rk=getattr(S, 'rk', 0), rk2=getattr(S, 'rk2', 0), cap=sum(p >= 1e7 for p in own_), nown=len(own_), reg=int(len(np.unique(S.reg[S.has]))))
def at(t):
    S = px.space(bare, pose(bare, t), H, off, sc['rho'], old=S0, dt=dt); q = rate(bare, t).ravel(); w, _, F, e = stepx.step(S, S0, u0, z0, q, q0, t); return e['K'], look(S), float(e['D'])
def diff(p, q):
    """what differs between two poses"""
    r = {}; A, B = p['plain'], q['plain']; sm = [L for L in A if L in B]
    ch = [(L, len(B[L][0])-len(A[L][0])) for L in sm if len(A[L][0]) != len(B[L][0])]; r['full'] = [[*L, n, min(A[L][0]+B[L][0])] for L, n in ch]            # a full-strength row comes or goes in a cell that stays
    r['cells'] = [len(set(B)-set(A)), len(set(A)-set(B))]
    A2, B2 = p['part'], q['part']; ch = [(L, len(B2[L][0])-len(A2[L][0])) for L in A2 if L in B2 and len(A2[L][0]) != len(B2[L][0])]; r['soft'] = [[*L, n, min(A2[L][0]+B2[L][0]), B2[L][1]] for L, n in ch]   # a soft row comes or goes
    r['split'] = len(set(B2) ^ set(A2)); z = lambda x, L: x.get(L, 0. if L in p['v'] and L in q['v'] else None)
    dv = []
    for L in set(p['v']) | set(q['v']):
        e = [w['v'].get(L, 0. if L in w['plain'] and L not in w['v'] else 1.) for w in (p, q)]; dv.append(abs(e[0]-e[1]))
    dk = [abs(p['tie'].get(L, 1.)-q['tie'].get(L, 1.)) for L in set(p['tie']) | set(q['tie'])]
    r.update(dv=max(dv, default=0.), dvs=sum(dv), dtie=max(dk, default=0.), dties=sum(dk), dn=max(abs(np.array(p['tn'])-np.array(q['tn'])), default=0.) if len(p['tn']) == len(q['tn']) else 1., dnd=q['nd']-p['nd'], drows=q['rows']-p['rows'], drk=q['rk']-p['rk'], drk2=q['rk2']-p['rk2'], dcap=q['cap']-p['cap'], down=q['nown']-p['nown'], dreg=q['reg']-p['reg'])
    return r
def state(l): v = list(l['v'].values()); k = list(l['tie'].values()); return dict(nv=sum(1e-2 < x < .99 for x in v), nk=sum(1e-2 < x < .99 for x in k), nd=l['nd'], rows=l['rows'], small=min(a for w in (l['plain'], l['part']) for x, _ in w.values() for a in x), rk=l['rk'], rk2=l['rk2'], cap=l['cap'])
c0 = time.time(); os.makedirs('out', exist_ok=True); T = [T0+D*k for k in range(N)]; K = []; Dd = []; st = []; I = []; pr = None
f = 'out/rowk_%s_h%g_%g_%s_%g.json.gz' % (nm, H, T0, vn, D); Z = []
def save(): gzip.open(f, 'wt').write(json.dumps(plain(dict(scene=nm, h=H, dt=dt, var=vn, d=D, t=T[:len(K)], K=['%.12e' % x for x in K], D=Dd, st=st, iv=I, zoom=Z))))
for k, t in enumerate(T):
    a, l, d = at(t); K.append(a); Dd.append(d); st.append(state(l))
    if pr: I.append(diff(pr, l))
    pr = l
    if k % 32 == 31: save()
save(); print(f, round(time.time()-c0), flush=True)
def halve(k, kind, lev):
    a, b = T[k], T[k+1]; A, B = at(a), at(b); sl = np.median(np.diff(K)/D); r = [dict(w=b-a, dK='%.6e' % (B[0]-A[0]))]
    tg = None
    if kind == 'birth': e = diff(A[1], B[1])['full']; tg = tuple(e[0][:3]); cnt = lambda l: len(l['plain'].get(tg, ([], 1))[0]); na = cnt(A[1])
    for _ in range(lev):
        m = .5*(a+b); M = at(m)
        if kind == 'birth': left = cnt(M[1]) != na
        else: left = abs(M[0]-A[0]-sl*(m-a)) > abs(B[0]-M[0]-sl*(b-m))
        if left: b, B = m, M
        else: a, A = m, M
        r.append(dict(w=b-a, dK='%.6e' % (B[0]-A[0])))
    Z.append(dict(kind=kind, k=k, t=a, target=tg, trace=r, left=diff(A[1], B[1]), slope=sl)); save()
rng = np.random.default_rng(4)
b = [k for k, i in enumerate(I) if i['full']]
for k in sorted(rng.permutation(b)[:NB].tolist()) if b else []: halve(k, 'birth', 16)
g = np.abs(np.diff(K)-np.median(np.diff(K)))
for k in np.argsort(-g)[:NR].tolist(): halve(k, 'rough', 14)
print('zooms', len(Z), round(time.time()-c0), flush=True)
