"""Voxel de Rham algebra: count of divergence-free face fluxes that are not curls of an edge potential vanishing on solids.
Scenes are lists of declared solids in a padded box; fluid voxels on the outer face are open ends."""
import numpy as np, itertools, sys
from scipy import ndimage, linalg

def inc(n):
    """index maps for edges (axis a), faces (normal a), cells"""
    sh = lambda a, kind: tuple((n[b] if (b == a) == (kind == 'e') else n[b]+1) for b in range(3))
    return [sh(a,'e') for a in range(3)], [sh(a,'f') for a in range(3)]

def on(solid):
    """closed cells of a solid: vertices, edges, faces that belong to a solid voxel"""
    n = solid.shape; P = np.pad(solid, 1)
    def tch(axes):  # entity thin in 'axes'
        out = np.zeros([n[b]+(1 if b in axes else 0) for b in range(3)], bool)
        for off in itertools.product(*[(0,1) if b in axes else (1,) for b in range(3)]):
            out |= P[tuple(slice(off[b], off[b]+out.shape[b]) for b in range(3))]
        return out
    V = tch((0,1,2)); E = [tch([b for b in range(3) if b != a]) for a in range(3)]; F = [tch([a]) for a in range(3)]
    return V, E, F

def betti(solid):
    V,E,F = on(solid); chi = V.sum()-sum(e.sum() for e in E)+sum(f.sum() for f in F)-solid.sum()
    b0 = ndimage.label(solid, np.ones((3,3,3)))[1]
    b2 = ndimage.label(~np.pad(solid,1))[1]-1
    return b0, b0+b2-chi, b2

def ops(n):
    es, fs = inc(n)
    eo = np.cumsum([0]+[np.prod(s) for s in es]); fo = np.cumsum([0]+[np.prod(s) for s in fs])
    eid = [eo[a]+np.arange(np.prod(es[a])).reshape(es[a]) for a in range(3)]
    fid = [fo[a]+np.arange(np.prod(fs[a])).reshape(fs[a]) for a in range(3)]
    C = np.zeros((fo[3], eo[3])); D = np.zeros((np.prod(n), fo[3])); cid = np.arange(np.prod(n)).reshape(n)
    G = np.zeros((eo[3], np.prod([k+1 for k in n]))); vid = np.arange(G.shape[1]).reshape([k+1 for k in n])
    lo = lambda X,b: np.take(X, range(X.shape[b]-1), b).ravel(); hi = lambda X,b: np.take(X, range(1,X.shape[b]), b).ravel()
    for a in range(3):
        b, c = (a+1)%3, (a+2)%3; f = fid[a].ravel()
        C[f, hi(eid[c],b)] += 1; C[f, lo(eid[c],b)] -= 1; C[f, hi(eid[b],c)] -= 1; C[f, lo(eid[b],c)] += 1
        D[cid.ravel(), hi(fid[a],a)] += 1; D[cid.ravel(), lo(fid[a],a)] -= 1
        G[eid[a].ravel(), hi(vid,a)] += 1; G[eid[a].ravel(), lo(vid,a)] -= 1
    assert abs(D@C).max() == 0 and abs(C@G).max() == 0
    return C, D, G, fid, fs

def rank(A):
    if min(A.shape) == 0: return 0, 0.
    s = linalg.svdvals(A); r = int((s > 1e-9).sum()); return r, (s[r] if r < len(s) else 0.)

def handles(solid, C, G):
    """closed, not exact edge fields of one body, from its own cells only"""
    V,E,F = on(solid); e = np.concatenate([x.ravel() for x in E]); f = np.concatenate([x.ravel() for x in F])
    if not e.any(): return np.zeros((len(e),0))
    A = np.vstack([C[np.ix_(f,e)], G[np.ix_(e,V.ravel())].T])   # closed and orthogonal to gradients
    N = linalg.null_space(A, rcond=1e-10); H = np.zeros((len(e), N.shape[1])); H[e] = N
    return H

def laplace(n, free, fid, solidF):
    """staggered viscous form; a wall beside a face at half a cell"""
    m = sum(x.size for x in fid); K = np.zeros((m,m)); fr = np.zeros(m,bool); fr[free] = True
    for a in range(3):
        X = fid[a]
        for b in range(3):
            l, h = lo_hi(X, b)
            for i,j in zip(l,h):
                w = 2. if (b != a and fr[i] != fr[j]) else 1.
                K[i,i]+=w; K[j,j]+=w; K[i,j]-=w; K[j,i]-=w
    return K[np.ix_(free,free)]
def lo_hi(X,b): return np.take(X, range(X.shape[b]-1), b).ravel(), np.take(X, range(1,X.shape[b]), b).ravel()

def scenes():
    n = (9,9,9); Z = lambda: np.zeros(n,bool)
    def shell(ports=()):
        s = np.ones(n,bool); s[1:-1,1:-1,1:-1] = False
        for p in ports: s[p] = False
        return s
    def bx(*r):
        s = Z(); s[tuple(slice(*q) for q in r)] = True; return s
    ring = bx((2,7),(2,7),(4,5)); ring[3:6,3:6,4] = False
    S = {}
    S['box alone'] = [shell()]
    S['one cube'] = [shell(), bx((3,5),(3,5),(3,5))]
    S['two cubes'] = [shell(), bx((2,4),(3,5),(3,5)), bx((5,7),(3,5),(3,5))]
    S['ring'] = [shell(), ring]
    S['ring, rod through it'] = [shell(), ring, bx((4,5),(4,5),(2,7))]
    r1 = bx((1,6),(2,7),(4,5)); r1[2:5,3:6,4] = False; r2 = bx((3,8),(4,5),(2,7)); r2[4:7,4,3:6] = False
    S['two linked rings'] = [shell(), r1, r2]
    e8 = bx((2,7),(2,7),(4,5)); e8[3,3:6,4] = False; e8[5,3:6,4] = False
    S['figure of eight'] = [shell(), e8]
    t = bx((2,7),(2,7),(2,7)); t[4,4,:] = False; t[4,:,4] = False; t[:,4,4] = False
    S['cube, crossed tunnels'] = [shell(), t]
    ch = bx((2,7),(2,7),(2,7)); ch[3:6,3:6,3:6] = False
    S['sealed chamber'] = [shell(), ch]
    cm = ch.copy(); cm[4,4,6] = False; S['chamber, one mouth'] = [shell(), cm]
    cm = cm.copy(); cm[4,4,2] = False; S['chamber, two mouths'] = [shell(), cm]
    q = slice(2,7); zlo, zhi = (q,q,0), (q,q,8)
    S['pipe, 2 open ends, cube in it'] = [shell((zlo,zhi)), bx((3,5),(3,5),(3,5))]
    S['pipe, 3 open ends'] = [shell((zlo,zhi,(8,slice(3,6),slice(3,6))))]
    S['pipe, rod out of both ends'] = [shell((zlo,zhi)), bx((4,5),(4,5),(0,9))]
    S['pipe, ring in it'] = [shell((zlo,zhi)), ring]
    S['CONTACT column touches both walls'] = [shell(), bx((4,5),(4,5),(1,8))]
    u = ring.copy(); u[:,6,4] = False; l = bx((2,7),(6,7),(4,5))
    S['CONTACT U and lid, faces'] = [shell(), u, l]
    u2 = ring.copy(); u2[2:7,6,4] = False; l2 = bx((2,7),(6,7),(5,6))
    S['CONTACT U and lid, edges only'] = [shell(), u2, l2]
    u3 = u.copy(); u3[6,5,4] = False; l3 = l.copy(); l3[6,6,4]=False; l3[2:6,6,4]=True; x = bx((6,7),(5,6),(5,6)); 
    S['CONTACT chain of 3, one corner-edge'] = [shell(), u3, l3, x]
    S['CONTACT ring lies on the floor'] = [shell(), np.roll(ring,-3,2)]
    return n, S

if __name__ == '__main__':
    n, S = scenes(); C, D, G, fid, fs = ops(n); rng = np.random.default_rng(4)
    print('scene | needed | loops of the union | body by body | flux+pressure against potential+numbers | one left out | all left out | pump load, each one left out | largest dropped sv')
    for name, parts in S.items():
        U = np.logical_or.reduce(parts); V,E,F = on(U)
        e = ~np.concatenate([x.ravel() for x in E]); f = ~np.concatenate([x.ravel() for x in F]); c = ~U.ravel()
        Cf = C[np.ix_(f,e)]; Df = D[np.ix_(c,f)]
        rc, s1 = rank(Cf); rd, s2 = rank(Df); need = f.sum()-rd-rc
        per = [betti(p)[1] for p in parts]
        K = laplace(n, np.where(f)[0], fid, None)
        # smooth load
        load = np.concatenate([(np.sin(np.indices(fs[a])*rng.uniform(.2,.7,(3,1,1,1))+rng.uniform(0,6,(3,1,1,1))).prod(0)+.5*rng.normal()).ravel() for a in range(3)])[f]
        def en(B):
            if B.shape[1] == 0: return 0.
            Q, s, _ = linalg.svd(B, full_matrices=False); Q = Q[:, s > 1e-9*s[0]]
            y = Q.T@load; return y@linalg.solve(Q.T@K@Q, y, assume_a='pos')
        ref = en(linalg.null_space(Df, rcond=1e-10))   # what flux + pressure rows give
        Hu = (C@handles(U, C, G)); assert abs(Hu[~f]).max(initial=0) < 1e-9; Hu = Hu[f]
        Hb = np.hstack([C@handles(p, C, G) for p in parts])
        okb = abs(Hb[~f]).max(initial=0) < 1e-9
        # second load: a pump, i.e. a load that does no work on any curl
        qC = linalg.orth(Cf, rcond=1e-10); ND = linalg.null_space(Df, rcond=1e-10); pump = ND@(ND.T@load); pump = pump-qC@(qC.T@pump)
        def pr(H):
            global load
            keep = load; load = pump; r = en(np.hstack([Cf, H])); load = keep; return r
        pumps = [pr(np.delete(Hu, k, 1))/pr(Hu)-1 for k in range(Hu.shape[1])] if Hu.shape[1] else []
        full = en(np.hstack([Cf, Hu])); one = en(np.hstack([Cf, Hu[:,1:]])) if Hu.shape[1] else np.nan; none = en(Cf)
        body = f'{en(np.hstack([Cf, Hb[f]]))/ref-1:+.1e}' if okb else 'touch another body'
        print(f'{name} | {need} | {betti(U)[1]} (fields {Hu.shape[1]}) | {sum(per)} {[int(v) for v in per]} err {body} | {full/ref-1:+.1e} | {one/ref-1:+.3f} | {none/ref-1:+.3f} | {' '.join(f'{v:+.2f}' for v in pumps)} | {max(s1,s2):.0e}', flush=True)
