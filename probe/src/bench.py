"""bench.py CODE SCENES key=value ... [map=1]: the holding force of a dense scene, and single loads; map=1: where the error of the force is made.
CODE lean: drop = none | wlay (no layer functions at the walls) | wfac (no wall factor of the walls) | wall (neither) | blay (no layers at the body) | lay (no layers at all) ; CODE str, lat: options of the form (w or W: depth of the coat; wk: lattice lines at the walls; ri: finer cells away from the walls)
map: force error = a(uh - u, wh - w) exactly: u the flow with the old flow in it, w the push of the body alone, both at the told speed; h: the form's; a = density/step x u.w + 2 D:D. Told by way from the body and from the walls."""
import sys, time, json, numpy as np
from scene8 import Scene, inpoly
import score8, strf, fem8
from scipy.spatial import cKDTree
def lean(S, h, o):
    import lean_yardstick as L
    drop = o.get('drop', 'none'); R = np.array([[0, 0], [S.room[0], 0], S.room, [0, S.room[1]]], float)
    class Sp(L.Space):
        def rows(s, X, ij, strain):
            H, Q = L.shapes(X, s.seg, s.cur, s.nb+1, s.nk, s.Ls, s.D, s.gs, s.ct); nc, nk, nl = s.nb+1, s.nk, len(s.Ls); no = nc*nk; b = no+nk*nl
            if drop in ('wfac', 'wall'): Q[:, :nk] = 0
            if drop in ('wlay', 'wall', 'lay'): Q[:, no:b] = 0
            if drop in ('blay', 'lay'): Q[:, b:] = 0
            if drop == 'bfac': Q[:, nk:2*nk] = 0
            return L.table(X, H, Q, s.ref, None, *(s.off+s.h*ij), s.h, strain)
    T = Sp([R, S.bodies[0].outline], [S.bodies[0].pose.c], (.37, float(o.get('offy', .21))), h, S.rho0, w=S.old if S.old else None, nk=int(o.get('nk', 3)), gs=1, reach=float(o.get('reach', 2)))
    A = T.solve(np.eye(3))[1]; k = S.bodies[0].J/S.bodies[0].area; V = np.array(S.hold['V'], float) if S.hold else np.zeros(3); C, F = T.solve(V[:, None], 1.); W = T.solve(V[:, None], 0.)[0]; F = F[:, 0]*[1, 1, 1]; P = np.linalg.inv((A+A.T)/2)*np.outer([1, 1, k], [1, 1, k])
    def four(x):
        o = np.zeros((len(x), 4, 2)); I = np.floor((x-T.off)/T.h).astype(int)
        for g in L.groups(I):
            c = np.stack([C[:, 0], W[:, 0]], 1)[T.index(I[g[0]])]
            for u in range(0, len(g), 4000): q = g[u:u+4000]; t = T.rows(x[q], I[g[0]], True); o[q] = np.stack([t[0]@c, t[1]@c, t[3]@c, t[2]@c], 1)
        return o
    return np.diag(P), F, T.n, T.npt, four
def held(S, P): return score8.held(S, P)
def combos(S, P):
    b = S.bodies[0]; i = [S.names.index(n) for n in S.hold['loads']]; o = S.names.index('old'); P = (P+P.T)/2; k = b.J/b.area; v = np.array(S.hold['V'], float)*[1, 1, k]; Q = P[np.ix_(i, i)]; c = np.zeros((len(S.names), 2)); c[i, 0] = np.linalg.solve(Q, v-P[i, o]); c[o, 0] = 1; c[i, 1] = np.linalg.solve(Q, v); return c
def new(S, h, o, code):
    if code == 'str':
        z = {k: float(v) for k, v in o.items()}; z['depth'] = int(z.get('depth', 4)); z['nq'] = int(z.get('nq', 6)); f = strf.Form([dict(poly=b.outline, mu=None if b.rigid else b.stiff, rho=b.rho, th=b.pose.th, K=b.K) for b in S.bodies], S.room, S.rho0, h=h, vary=0, **z).solve(len(S.names), S.force); P, n, npt = f.P, f.n, f.npt; print('   knots', [np.round(k[3:-3], 3).tolist() for k in f.R.k], 'res %.0e' % f.res)
        def four(x): r = f.rows(x); c = f.c@combos(S, P); return np.stack([r[0]@c, r[1]@c, 2*(r[2]@c), r[3]@c+r[4]@c], 1)
    else:
        import latf; z = dict(W=1., lays=1); z.update({k: float(v) for k, v in o.items()}); f = latf.Form(S, h, **z).build().solve(); P, n, npt = f.Pw, f.n, f.pts
        def four(x): G = f.rows(x, S.where(x))[0]; c = f.x@combos(S, P); return np.stack([G[2]@c, -(G[1]@c), 2*(G[4]@c), G[5]@c-G[3]@c], 1)
    return np.diag(P), held(S, P) if S.hold else np.zeros(3), n, npt, four
def true_four(S):
    import ref8, fem8; F = ref8.solved(S, ref8.tris(S, 1.), 'pardiso'); c = combos(S, F.P); u = F.u@c; k = cKDTree(F.V[F.T].mean(1))
    def four(x):
        _, e = k.query(x, 40); r = np.einsum('pcij,pcj->pci', F.Ji[e], x[:, None]-F.a[e]); q = np.minimum(r.min(2), 1-r.sum(2)); j = q.argmax(1); i = np.arange(len(x)); e = e[i, j]; f, fx, fy = [z@F.C for z in fem8.mono(F.k, r[i, j])]; J = F.Ji[e]; gx = fx*J[:, 0, 0, None]+fy*J[:, 1, 0, None]; gy = fx*J[:, 0, 1, None]+fy*J[:, 1, 1, None]; U = [u[F.G[e]+d*F.N] for d in (0, 1)]; m = lambda a, b: np.einsum('pn,pnl->pl', a, b); return np.stack([m(f, U[0]), m(f, U[1]), 2*m(gx, U[0]), m(gy, U[0])+m(gx, U[1])], 1)
    return four, held(S, F.P)
def themap(S, four, F, tr, Ft, h):
    M = strf.Form([dict(poly=b.outline, mu=None, rho=0., th=0.) for b in S.bodies], S.room, S.rho0, h=.5, w=2, wk=4, depth=4, sheet=S.d.get('sheet')); x, w = M.x[M.tag < 0], M.wt[M.tag < 0]; b = strf.segd(x, S.bodies[0].outline); a = np.min([x[:, 0], S.room[0]-x[:, 0], x[:, 1], S.room[1]-x[:, 1]], 0); e = np.zeros(len(x)); m0 = np.zeros((len(x), 2))
    for q in np.array_split(np.arange(len(x)), len(x)//6000+1): d = four(x[q])-tr(x[q]); s = np.array([S.rho0, S.rho0, 1, 1])[None, :]; e[q] = w[q]*(d[:, :, 0]*d[:, :, 1]*s).sum(1); m0[q] = w[q, None]*(d**2*s[..., None]).sum(1)
    V = np.array(S.hold['V'], float); size = np.linalg.norm(Ft[[2]] if V[2] else Ft[:2]); B = [0, .02, .05, .1, .2, .4, .7, 1, 1.5, 2, 9]; near = b < a; H = lambda y, k: (100/size*np.histogram(y[k], B, weights=e[k])[0]).round(2).tolist()
    print('   MAP points %d. force error by the sum over places %.3f %%, by the read-out %.3f %%' % (len(x), 100*e.sum()/size, 100*(F-Ft)@V/size)); print('   nearer to the WALLS: %.2f %%, by way from them, up to' % (100*e[~near].sum()/size), B[1:], H(a, ~near)); print('   nearer to the BODY: %.2f %%, by way from it' % (100*e[near].sum()/size), H(b, near))
    g = S.d.get('sheet')
    if g: k = np.hypot(*(x-np.array(g['c'])).T) < 1.5*g['R']; t = np.concatenate([(tr(x[k][q])[:, :2, 0]**2).sum(1) for q in np.array_split(np.arange(k.sum()), k.sum()//6000+1)]); print('   at the thin layer: miss of the flow %.2f %% of the energy there, its part of the force error %.3f %%' % (100*m0[k, 0].sum()/(S.rho0*(w[k]*t).sum()), 100*e[k].sum()/size))
    print('   miss of the flow (energy, both), walls : body', m0[~near].sum(0).round(4), m0[near].sum(0).round(4), flush=True)
if __name__ == '__main__':
    code, scenes = sys.argv[1:3]; o = dict(v.split('=') for v in sys.argv[3:]); mp = int(o.pop('map', 0)); cells = [float(v) for v in o.pop('cell', '1').split('/')]; many = [k for k in o if '/' in o[k]]; keys = many[0] if many else None
    for n in scenes.split(','):
        S = Scene('scenes/%s.json' % n); g = S.d.get('sheet'); fem8.FINE = (np.array(g['c']), g['R'], g['thick']) if g else None; z = np.load('refs/%s.npz' % n); b = held(S, z['P']) if S.hold else None; i = [S.names.index(k) for k in (S.hold['loads'] if S.hold else S.names)][:3]; tr = None
        for h in cells:
            for v in (o[keys].split('/') if keys else [None]):
                t = time.time(); p = dict(o); p.update({keys: v} if keys else {}); d, F, m, npt, four = (lean(S, h, p) if code == 'lean' else new(S, h, p, code)); d = d if len(d) == 3 else d[i]; e = 100*d/np.diag(z['P'])[i]-100; j = [2] if S.hold and S.hold['V'][2] else [0, 1]
                print(code, n, 'cell', h, p, 'HOLD off %.2f %%' % (100*np.linalg.norm((F-b)[j])/np.linalg.norm(b[j])) if S.hold else 'still', 'single', np.round(e, 2), 'n', m, 'pts', npt, '%ds' % (time.time()-t), flush=True)
                if mp and S.hold: tr = tr or true_four(S); themap(S, four, F, *tr, h)
