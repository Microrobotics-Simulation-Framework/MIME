"""python run3.py OUT.jsonl CASE GAP DIR RHO GAMMA KAPPA MODE [--count]: one body in a ball cavity in space, cells by pick3.py; full 6 x 6 resistance.
ball: radius 3 in 7, gap along direction DIR (0: the lattice axis, 1.. : random).  nest: ball radius 1 in a cavity 1 + 2 GAP.  rod: capsule radius GAP, length 1, near the middle of a cavity of 6, axis DIR"""
import sys, json, time, resource, numpy as np
from parts import Ellipsoid, Capsule, Box, Body
from union import URig, UDisc
import pick3, refs
EDGE = .25
DAMP, H0, BETA, GCG, RIM = 0, 1., 1., 0, np.inf
def damp(rig):
    """diagnosis only: every lift times (1 - w), which is 1 with zero change on the body and dies out over the weight's length"""
    old = rig.fields
    def f(X):
        w, gw, q, gq, cq = old(X); a = (1 - w)[:, None]; return w, gw, q * a, gq * a[:, None] - gw[:, :, None] * q[:, None], cq + q * w[:, None]
    rig.fields = f
LEN = 0.
def lengths(rig):
    """the weight with the body's own length: w = 1 / (1 + LEN Phi_body + h Phi_cavity); lift, rows, cells unchanged"""
    old = rig.fields
    def f(X):
        w, gw, q, gq, cq = old(X); h = rig.h; t = (1 / w - 1) / h; gt = -gw / (h * w * w)[:, None]; B = q.sum(1); e = (LEN - h); a = 1 / (1 + h * t + e * B * t)
        return a, -(a * a)[:, None] * ((h + e * B)[:, None] * gt + e * t[:, None] * gq.sum(2)), q, gq, cq
    rig.fields = f
def go(case, g, dr, rho, gam, kap, mode, count=False):
    t0 = time.time(); rng = np.random.default_rng([97, dr]); u = rng.standard_normal(3); u = u / np.linalg.norm(u) if dr else np.array([0., 0., 1.]); off = rng.random(3) if dr else np.array([.37, .21, 0.])
    if case == 'ball': RC, c = 7., off + (4. - g) * u; b = Body([Ellipsoid(c, 3.)], length=3.); sh = [pick3.ball(c, 3.), pick3.ball(off, RC, -1)]
    elif case == 'nest': RC, c = 1 + 2 * g, off + g * u; b = Body([Ellipsoid(c, 1.)], length=1.); sh = [pick3.ball(c, 1.), pick3.ball(off, RC, -1)]
    elif case == 'dot': RC, c = 6., off; b = Body([Ellipsoid(c, g)], length=g); sh = [pick3.ball(c, g), pick3.ball(off, RC, -1)]
    elif case == 'rod': RC, c = 6., off; s = .5 - g; b = Body([Capsule(c - s * u, c + s * u, g)], length=.5); sh = [pick3.capsule(c - s * u, c + s * u, g), pick3.ball(off, RC, -1)]
    elif case[0] == 'p':
        z = json.load(open('scn.json'))[case]; RC, off = z['cavity']['r'], np.array(z['cavity']['c']); sh = []; B = []
        if g > 0:                                       # two parallel slabs: the second moved to gap g
            A_, B_ = z['bodies']; n_ = np.array(A_['parts'][0]['R'])[:, 2]; t_ = np.array(B_['parts'][0]['c']) - A_['parts'][0]['c']; f_ = t_ @ n_; m_ = (np.sign(f_) * (A_['parts'][0]['half'][2] + B_['parts'][0]['half'][2] + g) - f_) * n_; B_['centre'] = (np.array(B_['centre']) + m_).tolist(); B_['parts'][0]['c'] = (np.array(B_['parts'][0]['c']) + m_).tolist()
        for q in z['bodies']:
            w = q['parts'][0]
            if w['kind'] == 'box': x = Box(w['c'], w['half'], np.array(w['R'])); sh.append(pick3.box(w['c'], w['half'], w['R'], edge=EDGE))
            elif w['kind'] == 'capsule': x = Capsule(w['p'], w['q'], w['r']); sh.append(pick3.capsule(w['p'], w['q'], w['r']))
            else: x = Ellipsoid(w['c'], w['axes'], np.array(w['R'])); sh.append(pick3.ball(w['c'], w['axes'][0]))
            B.append(Body([x], q['centre'], q['length']))
        b = B; sh.append(pick3.ball(off, RC, -1))
    b = b if type(b) is list else [b]
    P = pick3.Pick3(sh, [-8.] * 3, H0, int(16 / H0), rho, gam, kap, beta=BETA, mode=mode, rim=RIM); S = P.sets(); rec = dict(case=case, edge=EDGE, damp=DAMP, len=LEN, h=H0, beta=BETA, gcg=GCG, rim=RIM if RIM < 1e9 else None, g=g, dir=dr, u=u.tolist(), rho=rho, gamma=gam, kappa=kap, mode=mode, levels=len(S), counted=int(sum(map(len, P.leaves()))), mark=P.mark(), capped=P.capped, work=P.work, t_pick=round(time.time() - t0, 1))
    if count: return rec
    rig = URig(b, Ellipsoid(off, RC), S, H0, 8.); LEN and lengths(rig); DAMP and damp(rig); dc = UDisc(rig); rec['leaves'] = len(dc.leaves); print(rec, flush=True); dc.assemble()
    from levels import Solver
    from loop import Sys, block_cg
    rec.update(unknowns=dc.n, closure=float(dc.closure)); rig.faces.clear(); sv = Solver(dc, log=lambda *x: None); Sy = Sys(sv)
    if GCG:
        from graph import Graph
        from gcg import loop
        gr = Graph(dc, Sy.B); dc.cf.clear(); dc.boxes.clear(); q, U = loop(Sy, dc.F, dc.G, 80, start=gr.start, read=gr.read, pj=gr.pj, back=gr.T); H = [dict(whole=q['history'][q['steps'] if q['steps'] is not None else -1][0], rows=q['rows_stop'])] * (q['steps'] or 80); p = gr.pj(gr.read(dc.F - Sy.l.Dty(Sy.l.Dx(U))))
    else: dc.B = None; dc.cf.clear(); dc.boxes.clear(); U, p, H = block_cg(Sy, dc.F, dc.G, limit=80, keep=False)
    DU, x = Sy.l.Dx(U), dc.F.T @ U; R = dc.D0 - x - x.T + DU.T @ DU; R2 = dc.D0 - x - dc.G.T @ p
    n = np.linalg.norm; T = np.kron(np.eye(2), 1.) if 0 else None
    rec.update(R=R.tolist(), whole=float(H[-1]['whole']), rows=float(H[-1]['rows']), steps=len(H), reaction=float(n(R2 - R) / n(R)), along=float(u @ R[:3, :3] @ u), across=float((np.trace(R[:3, :3]) - u @ R[:3, :3] @ u) / 2), spin=float(u @ R[3:6, 3:6] @ u), tumble=float((np.trace(R[3:6, 3:6]) - u @ R[3:6, 3:6] @ u) / 2))
    if case in ('ball', 'nest'): a_ = 3 if case == 'ball' else 1; rec['exact'] = refs.f_exact(round(RC - a_ - g, 12), a_, repr(round(RC, 12))) if g > 2e-6 else None
    rec.update(seconds=round(time.time() - t0, 1), peak=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); return rec
if __name__ == '__main__':
    a = sys.argv; DAMP = int('--damp' in a); LEN = float(a[a.index('--len') + 1]) if '--len' in a else 0.; GCG = int('--gcg' in a); RIM = float(a[a.index('--rim') + 1]) if '--rim' in a else np.inf; H0 = float(a[a.index('--h') + 1]) if '--h' in a else 1.; BETA = float(a[a.index('--beta') + 1]) if '--beta' in a else 1.; EDGE = float(a[a.index('--edge') + 1]) if '--edge' in a else .25; r = go(a[2], float(a[3]), int(a[4]), float(a[5]), float(a[6]), float(a[7]), a[8], '--count' in a); open(a[1], 'a').write(json.dumps(r) + '\n'); print({k: v for k, v in r.items() if k != 'R'}, flush=True)
