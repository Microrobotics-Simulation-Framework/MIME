"""Cases, poses, one record per arm.  drv.py <out> <case> <arms a/b> key=val ... pose ...
case: disc:<gap>[:<R>] (size rule for the levels), flat:<gap>[:<tilt>] (stadium 4 x 3 over the wall, levels at the throat), or an id of bench_cases (key reg: throat, none)
pose: r<i>, t<i> (24 and 10), s@a (a line s above the wall), ox:oy:a, or V<x>,<y>,<s>,<a>: ONE vertex of the coarse lattice at the world point (x, y) moved s along the inner normal of the nearest surface into the fluid, lattice at angle a
keys: L q tol ng r passes qr (0/1) mass (0/1) m rows (1: also the LU with row 1 of the pieces under 1e-3 left out)"""
import sys, json, time, numpy as np, bz, boxq as boxp, rule4, bench_cases as bc
rng = np.random.default_rng(3); RP = [(*rng.random(2), float(rng.random() * np.pi / 2)) for _ in range(24)]
rng = np.random.default_rng(5); TP = [(*rng.random(2), float(rng.random() * np.pi / 2)) for _ in range(10)]
def closed(g, R=6.): a = np.arccosh(1 + g / R); return 4 * np.pi / (a - np.tanh(a))
def sdist(X, A, B): d = B - A; t = np.clip(((X - A) @ d) / (d @ d), 0, 1); return np.hypot(*(X - A - t[:, None] * d).T)
def throat(S, m):
    def f(p, X, hp):
        on = np.zeros(len(X), bool)
        for a, b in S: on |= sdist(X, p.g.L(np.array(a, float)), p.g.L(np.array(b, float))) <= m * hp / 2 + hp * np.sqrt(.5)
        return on
    return f
class Notch(bc.Pieces):
    """Pieces takes the sign from the nearest piece, which is a tie at a sharp re-entrant corner: there the point is in the solid"""
    def sd(s, x):
        d = super().sd(x); X = s.local(x); return np.where(abs(d) >= np.hypot(X[..., 0], X[..., 1]) * (1 - 1e-12), -abs(d), d)
class Slot(bc.Pieces):
    def sd(s, x):
        d = super().sd(x); X = s.local(x)
        for q in s.p:
            if q[0] == 'l':
                for e in q[1:3]:
                    if abs(e[1]) < 1e-12: d = np.where(abs(d) >= np.hypot(X[..., 0] - e[0], X[..., 1] - e[1]) * (1 - 1e-12), -abs(d), d)
        return d
def case_of(n, q=1., m=8., reg='throat'):
    k, *z = n.split(':'); base = dict(bc.CASES['C1.g0.01'], poses={})
    if k == 'disc': g = float(z[0]); R = float(z[1]) if len(z) > 1 else 6.; return dict(base, bodies=[bc.Disc((0, R + g), R)]), rule4.Rule(g, R, qf=q), g
    if k == 'flat':
        g = float(z[0]); th = float(z[1]) if len(z) > 1 else 0.; low = 4 * abs(np.sin(th)) + 3; return dict(base, bodies=[bc.stadium(4., 3., (0, low + g), th)]), throat([((-4 * np.cos(th), 0), (-4 * np.cos(th), g)), ((0, 0), (0, g)), ((4 * np.cos(th), 0), (4 * np.cos(th), g))], m), g
    if k == 'slot':                                                           # a block with a straight slot from below, width z[0], depth z[1], closed end at (0, 9)
        w = float(z[0]) / 2; dp = float(z[1]); lo = -dp - 0.; P = bc.fillet([(-4, lo), (-w, lo), (-w, 0), (w, 0), (w, lo), (4, lo), (4, 3), (-4, 3)], [1., .3, 0., 0., .3, 1., 1., 1.]); return dict(base, bodies=[Slot([v for v in P if not (v[0] == 'a' and v[2] == 0)], (0, 9), 0.)]), (throat([((0, 9), (0, 8.99))], m) if reg == 'throat' else lambda p, X, hp: np.zeros(len(X), bool)), None
    if k == 'notch':                                                          # a block with a sharp V notch from below, tip at (0, 9), half width of the mouth w = z[0]; a fluid tip between two no-slip faces
        w = float(z[0]); P = bc.fillet([(-4, -3), (-w, -3), (0, 0), (w, -3), (4, -3), (4, 3), (-4, 3)], [1., .3, 0., .3, 1., 1., 1.]); return dict(base, bodies=[Notch([v for v in P if not (v[0] == 'a' and v[2] == 0)], (0, 9), 0.)]), throat([((0, 9), (0, 8.99))], m), None
    if reg == 'ends': x0, x1, y0, y1 = bc.CASES[n]['box'].b; return bc.CASES[n], throat([((x, y), (x, y * .999)) for x in (x0, x1) for y in (y0, y1)], m), None
    c = bc.CASES[n]; return c, (throat([((0, 0), (0, .01))], m) if reg == 'throat' else lambda p, X, hp: np.zeros(len(X), bool)), None
def foot(case, P):
    """unit normal into the fluid at a surface point, by central differences of the signed distance just inside the fluid"""
    P = np.array(P, float); e = 1e-5; f = lambda x: float(bc.fluid_sd(case, np.array(x)[None])[0]); n = np.array([abs_ for abs_ in (0., 0.)])
    for d in [(np.cos(t), np.sin(t)) for t in np.arange(16) * np.pi / 8]:
        if f(P + e * np.array(d)) > .9 * e: n = n + np.array(d)
    n /= np.hypot(*n); Q = P + 1e-3 * n; G = np.array([f(Q + (e, 0)) - f(Q - (e, 0)), f(Q + (0, e)) - f(Q - (0, e))]); return G / np.hypot(*G)
def pose_of(a, case, h):
    if a[0] == 'r': return RP[int(a[1:])]
    if a[0] == 't': return TP[int(a[1:])]
    if a[0] == 'V': x, y, s, t = (float(v) for v in a[1:].split(',')); n = foot(case, (x, y)); x, y = x + s * n[0], y + s * n[1]; c, i = np.cos(t), np.sin(t); return float((x * c + y * i) / h % 1.), float((-x * i + y * c) / h % 1.), t
    if a[0] == 'P': x, y, t = (float(v) for v in a[1:].split(',')); c, i = np.cos(t), np.sin(t); return float((x * c + y * i) / h % 1.), float((-x * i + y * c) / h % 1.), t      # P<x>,<y>,<a>: a coarse vertex at the world point
    if a[0] == 'T':                                                            # T<x>,<y>,<s>,<a>[,<y'>]: a lattice line X = const at a distance s from the point (x, y) along the axis a, the point itself y' of a cell above the next Y line: a tip that touches no node
        x, y, s, t, *f = (float(v) for v in a[1:].split(',')); c, i = np.cos(t), np.sin(t); return float((x * c + y * i + s) / h % 1.), float((-x * i + y * c) / h - (f[0] if f else .37)) % 1., t
    if ':' in a: return tuple(float(v) for v in a.split(':'))
    s, t = (float(v) for v in a.split('@')); return .37, float(s * np.cos(t) / h % 1.), t
def shp_sum(p):
    S = p.shp; f = lambda k: min((s for s in S if s[k] == s[k]), key=lambda s: s[k], default=None); w = lambda s: None if s is None else dict(piece=s[0], nown=s[1], eig=s[2], pay=s[3], row=s[4], asp=s[5], lev=s[6], faces=s[7], verts=s[8], at=[float(v) for v in p.g.W((p.ext[s[9]][[0, 2]] + p.ext[s[9]][[1, 3]]) / 2)])
    return dict(n=len(S), eig=w(f(2)), pay=w(f(3)), row=w(f(4)), least=w(min(S, key=lambda s: s[0], default=None)), odd=[(float(p.pc[c]), int(p.lv[c])) for c in sorted(getattr(p, 'odd', []), key=lambda c: p.pc[c])[:5]], nodd=len(getattr(p, 'odd', [])), nvert=sum(s[8] > 0 for s in S))
def one(out, cid, arms, a, L=6, q=1., tol=1e-4, ng=10, r=1e8, passes=2, qr=1, mass=0, m=8., rows=0, tag='', reg='throat', ext=0, quiet=0, lu1=1, fng=10):
    t0 = time.time(); case, sp_, g = case_of(cid, q, m, reg); po = pose_of(a, case, q); p = boxp.BP(case, q, po, sp_, int(L), tol, int(ng), int(ext)); p.fng = int(fng); U = bz.twists(p); ta = time.time() - t0; res = []
    for arm in arms:
        t = time.time(); p.assemble(arm); p.C = p.C[:3 * p.nleaf]; p.CL = p.CL[:3 * p.nleaf]; p.cq = p.cq[:3 * p.nleaf]; o = dict(tag=tag, case=cid, arm=arm, pose=a, po=po, L=int(L), Lf=p.Lf, q=q, tol=tol, ng=int(ng), nleaf=p.nleaf, ns=p.ns, nq=p.nq, area=p.area, tiny=sorted(float(v) for v in p.pc[p.pc < 1e-6])[:6], ntiny=int((p.pc < 1e-3).sum()), zero=p.nz)
        pw = (lambda S, mu: [float(v) for v in p.forces(S, mu, U)[:3, 0]] + [float(v[0] @ S[:, 0] + v[1] @ U[:, 0]) for v in p.flux.values()]) if p.flux else lambda S, mu: [-float(v) for v in np.einsum('ij,ij->j', U, p.forces(S, mu, U))]
        S, mu, xm, rs = bz.lu(p, U, 0., 0., pin=True); o.update(lu0=pw(S, mu), x_lu0=xm, res0=rs)
        if lu1: S, mu, xm, rs = bz.lu(p, U); o.update(lu=pw(S, mu), x_lu=xm, res=rs)
        else: o['lu'] = o['lu0']
        if rows: tiny = np.flatnonzero(p.pc < 1e-3); S, mu, _, _ = bz.lu(p, U, drop=3 * tiny); o.update(lu_off=pw(S, mu))
        if rows == 2: S, mu, _, _ = bz.lu(p, U, drop=3 * np.flatnonzero(p.pc < 1e-11)); o.update(lu_one=pw(S, mu))
        if qr and not p.flux: 
            met = 'block' if arm[2:] in ('X', 'F', 'S') else 'unit'; v, pv, xm, rw = bz.qr(p, U, r, met, int(passes)); pcl = p.pivcol % p.nn; own = [c for c in range(p.nleaf) if pcl in p.cells[c][0][:p.cells[c][1]]]; o.update(qr=v[-1], qr1=v[0], piv=pv, x_qr=xm, row=rw, r=r, metric=met, rowmin=p.rowmin, pivcells=len(own), pivpiece=min(float(p.pc[c]) for c in own))
        o['shp'] = shp_sum(p)
        if mass: v, pv, xm, rw = bz.qr(p, U, r, 'mass', 1); o.update(qrm=v[-1], pivm=pv)
        if p.flux:
            tot = lambda S: sum(float(v[0] @ S[:, 0] + v[1] @ U[:, 0]) for v in p.flux.values()); sg = p.C.T @ np.tile([1., 0, 0], p.nleaf) - sum(v[0] for v in p.flux.values()); o.update(source=float(p.qtot), defect=tot(S) - float(p.qtot), rowsum=float(abs(sg).max()), rowres=float(np.abs((p.C @ S + p.CL @ U - p.cq[:, None])[::3]).sum()))
            if arm[2:] in ('X', 'S', 'F'): o['defect_line'] = sum(p.outflow(S, U).values()) - float(p.qtot)
            else: o['defect_line'] = o['defect']
            if not quiet: print(f"   {a} {arm} order {int(ng)} source {o['source']:.6f} outflow - source {o['defect']:+.2e} (other rule {o['defect_line']:+.2e}) sum of rows - flux, largest entry {o['rowsum']:.1e} rows' residual {o['rowres']:.1e} force {o['lu'][:2]} odd {len(getattr(p, 'odd', []))}", flush=True)
        o.update(tasm=round(ta), sec=round(time.time() - t)); open(out, 'a').write(json.dumps(o) + '\n'); res.append(o)
        if not quiet: j = 0 if p.flux else 1; pc = lambda k: f"{100 * (o[k][j] / o['lu'][j] - 1):+.6f}" if k in o else '-'; S_ = o.get('shp', {}); print(f"{a:>24} {arm:4} L{p.Lf} n {p.ns} tiny {o['tiny'][:2]} | LU {o['lu'][j]:.6f} lu0 {pc('lu0')} qr {pc('qr')} (1: {pc('qr1')}) mass {pc('qrm')} off {pc('lu_off')} | piv {o.get('piv', 0):.0e} |x| {o.get('x_qr', 0):.0e} lu0 {o['x_lu0']:.0e} | odd {S_.get('nodd')} own {(S_.get('eig') or {}).get('eig', 0):.1e} pay {(S_.get('pay') or {}).get('pay', 0):.1e} | {ta:.0f}+{o['sec']} s", flush=True)
    return res
if __name__ == '__main__':
    out, cid, arms = sys.argv[1], sys.argv[2], sys.argv[3].split('/'); kw = {}
    for a in sys.argv[4:]:
        if '=' in a: k, v = a.split('='); kw[k] = v if k in ('tag', 'reg') else float(v)
        else:
            try: one(out, cid, arms, a, **kw)
            except Exception as e: import traceback; traceback.print_exc(limit=4); open(out, 'a').write(json.dumps(dict(error=repr(e), case=cid, pose=a, **kw)) + '\n')
