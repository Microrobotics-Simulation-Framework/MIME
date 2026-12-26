"""scenes 2 to 4. t2.py scene h 'mu,..' 'gap,..' 'out/ins/opt ..'"""
import sys, time
from soft import *
from t1 import err
import ref
def polyrad(Y, c):
    """distance of the outline Y from c along angle f, and its corners' angles"""
    n, k = edges(Y); a = np.arctan2(Y[:, 1]-c[1], Y[:, 0]-c[0])
    def rad(f): d = np.stack([np.cos(f), np.sin(f)], 1); g = d@n.T; return np.where(g > 1e-12, (k-n@np.asarray(c))/np.where(g > 1e-12, g, 1), 1e9).min(1)
    return rad, a
def two(g, mu, h, d, e, core=True): y = .8; return [sheet(2.1, y, 1.6, .5, mu, d, core, e), sheet(2.1, y+.5+g, 1.6, .5, mu, d, core, e)]
def twoload(g):
    def f(X): u = np.where(X[:, 1] > .8+.5+g/2, 1., -1.); o = 0*u; return np.stack([np.stack([o, -u]), np.stack([u, o]), np.stack([o, o-1]), np.stack([o, u*(1-3*((X[:, 0]-2.9)/.8)**2)])])
    return f
def inflow(q):
    """speed of the walls: only the top moves, lets out q in total"""
    return lambda X: np.stack([0*X[:, 0], np.where(X[:, 1] > 4-1e-9, q*30*(X[:, 0]/7)**2*(1-X[:, 0]/7)**2/7, 0.)], 1)
if __name__ == '__main__':
    sc, h = sys.argv[1], float(sys.argv[2])
    for arm in sys.argv[5:]:
        o, i, *op = arm.split('/'); kv = dict(x.split('=') for x in op if '=' in x); d, e = float(kv.get('d', h/2)), float(kv.get('e', .05)); kn = float(kv.get('kn', h/2)); kw = dict(out=o, ins=i, nq=int(kv.get('nq', 8)), shared='shared' in op, ng=3 if sc != 'two' else 5, face='face' in op, see='see' in op)
        Loop.half = 'sq' not in op
        for mu in map(float, sys.argv[3].split(',')):
            for g in map(float, sys.argv[4].split(',')):
                t = time.time(); x = ''
                if sc == 'two':
                    B = two(g, mu, h, d, e); F = Form(B, h, **kw); L = twoload(g); P, tag = ref.tensor([2.1, 3.7], [.8, 1.3, 1.3+g, 1.8+g], [(2.1, .8, 3.7, 1.3), (2.1, 1.3+g, 3.7, 1.8+g)], min(.02, g/3)); R = ref.solve(P, tag, (1, mu), L)['P']; A = F.solve(L)
                else:
                    if sc == 'disc': c = (3.6, 1+g); b = disc(c, 1., mu, int(np.ceil(2*np.pi/kn)))
                    if sc == 'rbox': c = (3.6, .8+g); b = rbox(c, 2.4, 1.6, .3, mu, int(np.ceil(7.5/kn)))
                    if sc == 'nook': r_ = float(kv.get('r', 1)); c = (r_+g, r_+g); b = disc(c, r_, mu, int(np.ceil(2*np.pi*r_/kn)))
                    b.c = np.array(c); b = b.rigid() if 'tied' in op else b; L = ref.loads(c, 1.2 if sc == 'rbox' else 1.); rad, a = polyrad(b.geo, c); m = int(kv.get('m', 128)); P, tag = ref.star(c, rad, -np.pi/2, m, 8, 14, kinks=a, pw=1.)
                    if sc != 'nook': R = ref.solve(P, tag, (1, mu), L)['P']; F = Form([b], h, **kw); A = F.solve(L)
                    else:
                        q = -area(b.geo); wall = inflow(q); R_ = ref.solve(P, tag, (1, mu), lambda X: 0*L(X)[:1], dirich=lambda X: wall(X).T[None], src=[[0, -1.]]); F = Form([b], h, given=dict(rate=-1., room=wall), **kw); A = F.solve(L); u = R_['u'].reshape(-1, 2); z = u[np.argmin(((R_['x']-c)**2).sum(1))]; v = F.vel(np.array([[c[0]+1e-6, c[1]+2e-6]]), 1)[0, 0]
                        print(arm, sc, 'h', h, 'mu', mu, 'gap', g, 'r', r_, '| spent %.5f true %.5f err %.2f%% | drift %s true %s | flux %.1e %.1e unk %d least %.0e %.0fs' % (F.diss, R_['D'][0, 0], 100*(F.diss/R_['D'][0, 0]-1), v.round(4), z.round(4), *F.flux, F.unk, F.least, time.time()-t), flush=True); continue
                if 'tied' in op: A, R = A[:2, :2], R[:2, :2]
                print(arm, sc, 'h', h, 'mu', mu, 'gap', g, '|', *('%.1f' % x for x in err(A, R)), '| unk %d rows %d least %.0e drop %d pts %d %.0fs' % (F.unk, F.nrow, F.least, F.dropped, F.npt, time.time()-t), flush=True)
