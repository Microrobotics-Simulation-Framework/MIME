"""cases.py: the case builder. C = build(kind, ...); C.S the stored system (bound.System), C.set_load(...); iterate(C, watch); certify(C, B).
 kind     arguments (defaults)                                    what
 pose     gap=.1, pose='r0' or (ox, oy, angle)                    disc R = 6 over a wall
 strip    s=1e-4                                                  a wall strip of thickness s, lattice along the wall
 tip      which='corner' | 'notch27' | 'notch9', s=1e-6           a lattice line at a distance s from a fluid tip
 stiff    factor=1e3, where='far' | 'near', gap, pose             one uncut cell with its energy multiplied
 thin     width=.1, length=8, tilt=.3, pose                       a needle in the open
 vertex   s=1e-8 (either sign), phi=0.4, angle=.6, gap            one coarse lattice vertex at a distance s from the disc's surface, at the angle phi from the lowest point
 line     delta=0 (part of a finest leaf), body='flat:0.1'        the flat lower face of the body a distance delta off a lattice line of every level (body='disc:<gap>': the disc's lowest point)
 levels: levels=1 is one level (cells of size 1), levels=d halves up to d - 1 times where the rig's size rule asks (disc: rule4.Rule; flat, notch: at the throat; thin: along the needle); C.info['levels'] is what came out."""
import time, hashlib, numpy as np, boxq, bz, drv, bench_cases as bc, rigsys, kern
from bound import System, Bound
def rig(kind, levels=1, gap=.1, pose='r0', s=None, which='corner', factor=1e3, where='far', width=.1, length=8., tilt=.3, phi=.4, angle=.6, delta=0., body='flat:0.1', quad=1e-4, ng=10):
    L = int(levels) - 1; mult = None; f = lambda *a: ','.join(repr(float(v)) for v in a)
    if kind in ('pose', 'stiff'): cid = f'disc:{gap!r}'
    elif kind == 'strip': cid = 'disc:5:0.6'; pose = f'{1e-4 if s is None else float(s)!r}@0'
    elif kind == 'tip': cid = {'corner': 'disc:0.01', 'notch27': 'notch:1.5', 'notch9': 'notch:0.5'}[which]; pose = 'T' + (f(18, 0, 1e-6 if s is None else s, 2.5) if which == 'corner' else f(0, 9, 1e-6 if s is None else s, -2.))
    elif kind == 'thin': cid = f'thin:{width / 2!r}:{length / 2!r}:{tilt!r}'
    elif kind == 'vertex': cid = f'disc:{gap!r}'; pose = 'V' + f(6 * np.sin(phi), 6 + gap - 6 * np.cos(phi), 1e-8 if s is None else s, angle)
    elif kind == 'line': cid = body; g = float(body.split(':')[1]); pose = (.37, (g + delta / 2 ** L) % 1., 0.)
    else: raise ValueError(kind)
    case, rule, _ = rigsys.body(cid, 'throat')
    if kind == 'thin' and L: u = length / 2 * np.array([np.cos(tilt), np.sin(tilt)]); o = np.array([.3, 9.2]); rule = drv.throat([(o - u, o + u)], 8.)
    po = tuple(float(v) for v in pose) if not isinstance(pose, str) else drv.pose_of(pose, case, 1.); p = boxq.BP(case, 1., po, rule, L, quad, int(ng)); p.assemble('BKS')
    if kind == 'stiff':
        i = np.array([p.g.W(b[[0, 2]] / 2 + b[[1, 3]] / 2) for b in p.bx]); full = p.pc > 1 - 1e-9; d = np.hypot(*(i - (np.array([10., 12.]) if where == 'far' else np.array([1.5, .6]))).T)
        if where == 'far': d[~full] = 1e9
        mult = (int(d.argmin()), float(factor))
    return p, cid, po, mult
class Case:
    def __init__(C, kind, loop='auto', **kw):
        t0 = time.time(); p, cid, po, stiff = rig(kind, **kw); C.p = p; C.kind = kind; al2 = np.ones(p.nleaf)
        if stiff: al2[stiff[0]] = stiff[1]
        R0 = [z[2][:, :2 * z[1]] * np.sqrt(al2[c]) for c, z in enumerate(p.cells)]; dK = np.zeros(p.ns); [np.add.at(dK, z[0], (r * r).sum(0)) for z, r in zip(p.cells, R0)]; al = np.flatnonzero(dK > 0); C.sc = 1 / np.sqrt(dK[al]); loc = np.full(p.ns, -1); loc[al] = np.arange(len(al)); C.al, C.mult = al, al2
        dof = [loc[z[0]] for z in p.cells]; assert all((d >= 0).all() for d in dof); R = [r * C.sc[d] for r, d in zip(R0, dof)]; C.Braw = p.C[:3 * p.nleaf, al].tocsr().multiply(C.sc[None]).tocsr(); area = np.add.reduceat(p.W, p.st[:-1])
        C.S = System(len(al), dof, R, C.Braw, area, sorted({(int(o[0]), int(o[1])) for _, _, o in p.ST}), sorted({z[0] for z in p.OF})); C.own = [int(np.linalg.matrix_rank(p.EE[c])) == p.cells[c][1] for c in range(p.nleaf)]
        jump = {int(o[k]) for _, _, o in p.ST for k in (0, 1) if p.lv[int(o[0])] != p.lv[int(o[1])]}
        C.info = dict(kind=kind, body=cid, pose=list(po), stiff=stiff, levels=p.Lf + 1, n=C.S.n, leaves=p.nleaf, tiny=float((p.pc).min()), odd=len(p.odd), regions=C.S.nreg, dropped_rows=[int(k) for k in C.S.dropped], leaves_beside_a_jump=len(jump), leaf_points_max=int(max(z[1] for z in p.cells)), leaf_maps_full_rank=all(C.own))
        # the loop: the rig's own block CG in the rows where it exists (one level), else projected CG with the factor of B B'
        C.solver = None; C.why = None
        if loop == 'proj': C.why = 'asked for'
        elif p.Lf: C.why = "levels: the rig's loop is one level only"
        else:
            try:
                q = rigsys.RigSys(p, stiff); C.solver = kern.Solver(q, q.patch); C.solver.build(); C.same = (float(abs(q.K - C.S.K).max()), float(abs(q.B - C.Braw).max()))
            except Exception as e: C.solver = None; C.why = 'refused: ' + repr(e)[:120]
        C.info.update(loop='rows' if C.solver is not None else 'projected CG', loop_why=C.why, sec=round(time.time() - t0, 1)); C.set_load('motions')
    def set_load(C, name='motions', seed=0, f=None, c=None, bound=None):
        """motions: the three rigid motions of body 0 (a block of 3); random; piece: random on the unknowns of the smallest piece; worst: f = -K w, w the direction where E over truth is largest (needs bound=), so that the first error is w; vector: f, c given"""
        S, p, rng = C.S, C.p, np.random.default_rng(seed); c_ = None
        if name == 'motions':
            KL = np.zeros((p.ns, 3)); [np.add.at(KL, z[0], C.mult[k] * (z[2].T[:2 * z[1]] @ z[2][:, 2 * z[1]:2 * z[1] + 3])) for k, z in enumerate(p.cells)]; f_ = KL[C.al] * C.sc[:, None]; c_ = -p.CL[:3 * p.nleaf, :3]
        elif name == 'random': f_ = rng.standard_normal((S.n, 1))
        elif name == 'piece': f_ = np.zeros((S.n, 1)); d = S.dof[int(np.argmin(S.area))]; f_[d, 0] = rng.standard_normal(len(d))
        elif name == 'worst': C.worst = bound.worst(seed=seed); f_ = -(S.K @ C.worst[1])
        else: f_, c_ = f, c
        C.craw = np.zeros((3 * S.N, np.shape(f_)[1])) if c_ is None else np.array(c_, float); S.load(f_, C.craw); C.load = name; return C
    def drag(C, x):
        """load 'motions' only: the 3 x 3 matrix of twice the energy (drag of the three motions) at the iterate x"""
        if not hasattr(C, 'LL'): C.LL = sum(C.mult[k] * (z[2][:, 2 * z[1]:2 * z[1] + 3].T @ z[2][:, 2 * z[1]:2 * z[1] + 3]) for k, z in enumerate(C.p.cells))
        assert C.load == 'motions'; y = C.S.Rb @ x; q = x.T @ C.S.f; return y.T @ y + q + q.T + C.LL
class Halt(Exception): pass
def iterate(C, watch, kmax=2000, bound=None):
    """calls watch(k, x) with the start (k = 0) and every iterate until it returns True, or kmax. -> dict(steps, end)"""
    S = C.S; last = [0]
    def w(k, x):
        last[0] = k
        if watch(k, x): raise Halt
    try:
        if C.solver is not None:
            s = C.solver; kern.bcg(s, s.start(C.craw), S.f, np.ones_like(S.f), w, tol=0., kmax=kmax)
        else: projcg(S, (bound or Bound(S)).G, w, kmax)
        end = 'kmax'
    except Halt: end = 'stopped'
    except (np.linalg.LinAlgError, FloatingPointError) as e: end = 'broke: ' + repr(e)[:80]
    return dict(steps=last[0], end=end)
def projcg(S, G, w, kmax):
    """CG on the kernel of the rows: residual projected by the factor of B B' (twice); K has unit diagonal; each load on its own"""
    B, Bt = S.Bk, S.Bk.T.tocsr()
    def P(r):
        for _ in range(2): r = r - Bt @ G(B @ r)
        return r
    x = Bt @ G(S.c[S.keep]); x = x + Bt @ G(S.c[S.keep] - B @ x); r = P(-(S.K @ x + S.f)); d = r.copy(); rr = (r * r).sum(0); w(0, x)
    for k in range(1, kmax + 1):
        q = S.K @ d; dq = (d * q).sum(0); a = np.where(dq > 0, rr / np.where(dq > 0, dq, 1), 0.); x = x + a * d; r = P(r - a * q); r2 = (r * r).sum(0); d = r + np.where(rr > 0, r2 / np.where(rr > 0, rr, 1), 0.) * d; rr = r2; w(k, x)
def build(kind, **kw): return Case(kind, **kw)
def certify(C, B=None, tol=1e-8, kmax=2000, first=3, every=1, after=0, see=None):
    """the run with its stop: the bound at every step from the third, stop at the first step where every load passes. after: steps run on past the stop. see(k, x, rec): for a scorer. -> (x, records)"""
    B = B or Bound(C.S); out = dict(C.info, load=C.load, tol=tol, k=[], rec=[], stop=None, stop_certified=None); keep = [None]
    def watch(k, x):
        if k < first or (k - first) % every:
            if see: see(k, x, None)
            return False
        r = B(x, tol); out['k'].append(k); out['rec'].append({a: np.asarray(v).tolist() for a, v in r.items()})
        if see: see(k, x, r)
        if out['stop'] is None and r['stop'].all(): out['stop'] = k; out['stop_certified'] = bool(r['certified'].all()); keep[0] = x.copy()
        return out['stop'] is not None and k >= out['stop'] + after
    out.update(iterate(C, watch, kmax, B)); return keep[0], out
def trace(C, kmax, bound=None):
    """one hash an iterate; with a bound, the bound is evaluated in between (it must not change a bit)"""
    H = []
    def w(k, x):
        if bound is not None: bound(x)
        H.append(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()); return k >= kmax
    iterate(C, w, kmax + 1); return H
