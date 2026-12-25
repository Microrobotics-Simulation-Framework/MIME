"""run3.py NAME key=value ...: one case (kind=hel: rod with a helical fin in a closed tube; kind=rod: endless rod with a straight fin). Numbers to out/NAME.json"""
import sys, json, os, time, resource, gc, math, numpy as np, scipy.linalg as sla
import cases, solid, lat3, form3, mg, gs, sec
from core import gauss
nr = np.linalg.norm
try: import ctypes; trim = ctypes.CDLL('libc.so.6').malloc_trim
except OSError: trim = lambda n: 0
def after(f):
    def g(*a): r = f(*a); trim(0); return r
    return g
mg.MG.stars, mg.MG.merge = after(mg.MG.stars), after(mg.MG.merge)                                 # give freed memory back between the steps
BASE = dict(kind='hel', rc=.35, rf=.9, tz=.1, P=1., ex=.2, ends=.3, h0=.25, L=2, sf=.125, sr=.0625, sc=.25, beta=1., split=1, seed=1, lift='whole', ns=64, nr=3, ng=4, nq=6, steps=45, solve=1)
def make(q):
    h0 = q['h0']
    if q['kind'] == 'hel':
        u = np.random.default_rng([20261, int(q['seed'])]).random(3); m = 2 * math.ceil((1.01 + h0 / 2) / h0); off = (u - .5) * h0; sol = solid.helix(q, off[0], off[1], h0 * (.05 + .9 * u[2])); nz = math.ceil(sol.zr[1] / h0 + 1e-9) + 1
        return lat3.Lattice3(sol, (-m * h0 / 2, -m * h0 / 2, 0.), h0, m, nz, int(q['L']), lat3.helix_want(sol, q), bool(q['split'])), *form3.rigid(sol.mid, q['rf']), [*map(float, off)]
    g = np.random.default_rng(int(q['seed'])); off = g.random(2) * .5; phi = float(g.random() * np.pi / 2); f = cases.turn(phi, off); al, rod, rim = q['al'], q['rod'], q['rim']; sol = solid.straight(q, f); p = lambda r, t: f(r * np.cos(t), r * np.sin(t)); L = int(q['L']); Lf = int(q.get('Lface', L)); sl = cases.seglist
    feat = [(sl([[*p(rim, s * al)] * 2 for s in (-1, 1)]), L), (sl([[*p(rod, s * al), *p(rim, s * al)] for s in (-1, 1)]), Lf)]; lo, hi = sol.tv[sol.nk > 0].min((0, 1)), sol.tv[sol.nk > 0].max((0, 1)); org = np.floor((lo + 1e-9) / h0) * h0; n = int(np.ceil((hi - org).max() / h0 + 1e-9)); c = f(0, 0)
    want = lambda k, x, h: any(k < l and (sec.distseg(x[0], x[1], h, S) < h).any() for S, l in feat); V0, M = form3.rigid(np.array([*c, 0.]), 1.); keep = [0, 1, 2, 5]
    return lat3.Lattice3(sol, (*org, 0.), h0, n, 1, L, want, bool(q['split']), True), V0[:, keep], M[:, :, keep], [*map(float, off), phi]
def go(q, log):
    t0 = time.time(); q = {**BASE, **q}; S, V0, M, off = make(q); fv = S.sol.volume if q['kind'] == 'hel' else S.sol.area[S.sol.nk > 0].sum() * q['h0']; cl = S.closure(*gauss(2)); res = dict(q=q, off=off, leaves=S.nl, levels=np.bincount(S.lv).tolist(), two_bits=int((S.bits > 1).sum()), most_bits=int(S.bits.max()), full=int(S.full.sum()), faces=len(S.face), volume=float(S.vol.sum()), volume_err=float(S.vol.sum() / fv - 1), closure=cl, lost=S.lost, sets=int(S.set.max() + 1), least=float((S.vol * 8.**S.lv / S.h0**3).min()), edges=int(S.sol.W.shape[1])); log({k: v for k, v in res.items() if k != 'q'}); jl = q.get('lifts', q['lift']).split('+')
    if not q['solve']: res['wall_s'] = time.time() - t0; return res
    for lf in jl:
        Fm = form3.Form3(S, V0, M, q.get('lk', q['h0']), lf, int(q['ng']), int(q['nq']), log, (.5 * math.sqrt(q['h0'] * q['tz']) if q.get('graded') else 0.)); o = dict(n=Fm.n, points=Fm.points, graded=Fm.graded, net=Fm.net, netB=Fm.netB, netBabs=Fm.netBabs, phimin=Fm.phimin, asm_s=time.time() - t0); log(lf, o); solve(S, Fm, q, o, log); res[lf] = o; del Fm; gc.collect()
    res['wall_s'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; return res
def solve(S, Fm, q, o, log):
    t1 = time.time(); mg.KEEP = False; mg.PARTS = True; mg.HITS.clear(); M = mg.MG(S, Fm, nmin=q.get('nmin', 10**9 if q['kind'] == 'rod' else 2), null='drop', log=log); D0_ = M.lev[0].D; GR = gs.Graph(Fm, S, D0_, M.perm, M.rowd, Fm.edge); assert GR.fail is None, GR.fail
    o.update(short=[[int(l.M.K), *map(int, b)] for l in M.lev for b in l.badT], gsets=int(GR.nset), bad=bool(GR.F.bad), cond=GR.F.cond, mg_levels=[(int(l.M.K), int(l.M.nc), int(l.n), len(l.pl)) for l in M.lev], bytes=8 * int(sum(l.pack[3].size for l in M.lev) + sum(l.D.nnz * 1.5 for l in M.lev) + sum(1.5 * (l.P.nnz + l.Tt.nnz) for l in M.lev[:-1]))); log(o['mg_levels'], 'short', o['short'], 'graph', o['gsets'], o['cond'], '%.0f s' % (time.time() - t1))
    K = lambda x: Fm.Dk.T @ (Fm.Dk @ x); B, Bt, F = Fm.B, Fm.Bt, Fm.F; G = GR.pj(Fm.G); o['datum_out'] = float(nr(G - Fm.G) / nr(Fm.G)); nG = nr(G, axis=0); nG = np.where(nG < 1e-10 * nG.max(), nG.max(), nG); E = lambda U: (lambda V: Fm.D0 - F.T @ U - U.T @ F + V.T @ V)(Fm.Dk @ U)
    def true(U, P): f = F + 100 * (Bt @ G); r = f - K(U) - 100 * (Bt @ GR.pj(B @ U)) - Bt @ P; g = G - GR.pj(B @ U); return float((np.sqrt((r**2).sum(0) + (g**2).sum(0)) / np.sqrt((f**2).sum(0) + (G**2).sum(0))).max())
    left = lambda U: float((nr(GR.pj(B @ U) - G, axis=0) / nG).max()); U = GR.start(G); Q = None; h = []; o['start'] = float(np.sqrt((nr(Fm.Dk @ U, axis=0)**2 / np.diag(E(U))).max()))
    for k in range(int(q['steps']) + 1):
        rr = F - K(U); p = GR.pj(GR.read(rr)); rr = rr - Bt @ p; h.append((true(U, p), left(U))); log('step', k, 'whole %.2e rows %.2e' % h[-1])
        if h[-1][0] < 1e-10 or k == q['steps'] or not np.isfinite(h[-1][0]): break
        if k > 12 and min(a for a, b in h[-4:]) > .5 * min(a for a, b in h[:-4]) and h[-1][0] < 1e-8: break                       # at rounding
        Z = mg.cyclec(M, rr); Z = Z - GR.T(GR.pj(B @ Z))
        if Q is not None: Z = Z - Q @ (Q.T @ K(Z)); Z = Z - Q @ (Q.T @ K(Z))
        Z = Z / nr(Fm.Dk @ Z, axis=0); _, r = np.linalg.qr(Fm.Dk @ Z); Qn = sla.solve_triangular(r, Z.T, trans='T').T; U = U + Qn @ (Qn.T @ rr); Q = Qn if q.get('three', 1) else None
    H = np.array(h); f = lambda t: next((int(i) for i in np.flatnonzero(H[:, 0] < t)), None); D = E(U); Rr = Fm.D0 - F.T @ U - G.T @ p; o.update(steps8=f(1e-8), steps10=f(1e-10), hist=h, D=D.tolist(), react=Rr.tolist(), asym=float(abs(Rr - Rr.T).max() / abs(D).max()), read_gap=float(abs(Rr - D).max() / abs(D).max()), least=float(np.linalg.eigvalsh((D + D.T) / 2)[0]), solve_s=time.time() - t1)
def val(v):
    for f in (json.loads, float):
        try: return f(v)
        except ValueError: pass
    return v
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); np.set_printoptions(linewidth=180, precision=7, suppress=True); q = {k: val(v) for k, v in (t.split('=') for t in sys.argv[2:])}; t0 = time.time(); log = lambda *a: print('[%5.0f s %5.2f now %5.2f peak GiB]' % (time.time() - t0, int(open('/proc/self/statm').read().split()[1]) * 4096 / 2**30, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), *a, flush=True)
    r = go(q, log)
    for k in ('whole', 'plain'):
        if k in r: print(k, r[k]['steps8'], r[k]['steps10'], 'asym', r[k]['asym'], 'reads', r[k]['read_gap'], '\n', np.array(r[k]['D']) / (r['q']['h0'] if r['q']['kind'] == 'rod' else 1))
    print('%.0f s %.1f GiB' % (r['wall_s'], r.get('rss_gib', 0))); json.dump(r, open('out/%s.json' % sys.argv[1], 'w'))
