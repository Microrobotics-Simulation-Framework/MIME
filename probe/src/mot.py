"""python mot.py OUT kind:where form dt nsteps l0 rate demand [seed offset]
Walls that recede or grow with no velocity of their own (u = 0 on them, equal densities), so a gap closes and opens and nothing else is demanded.
Unsteady Stokes, backward Euler, old field exact on new zones x old zones. Gap l(t) = |rate| pattern: l0 - rate t, turned round at the half (close, then open).
Each step: the reference answer (80-bit) carries the state; every solver arm solves the same step from scratch."""
import json, sys, time
import numpy as np
import bf, sv
from t2d import pose, System


class Old:
    def __init__(s, mesh, quad):
        s.mesh, s.quad, s.cache, s.U, s.umax = mesh, quad, {}, np.zeros(2), None


def main():
    out, c, form, dt, nst, l0, rate, dem = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8])
    kind, wh = c.split(':'); fm = {'none': 'none', 'bw': 'BW', 'bwi': 'BWi'}[form]
    quad = bf.Quad(8); half = nst // 2; f = open(out, 'w'); po = co = None; mesh = None
    for k in range(-1, nst + 1):
        kk = max(k, 0); t = kk * dt
        l = l0 - rate * (t if kk <= half else (2 * half * dt - t))
        b, regs, line, gaps = pose(kind, l, wh)
        if mesh is None:
            mesh = bf.Mesh(8, 8, regs); mesh.psi1[:] = True; old = Old(mesh, quad)
        sy = System(mesh, b, fm, line, quad, rr=0.0 if k < 0 else 1 / dt)
        sy.S.nd = sy.nd; pr = sv.Problem(sy); F = sy.F.copy()
        if k >= 0:
            L, _ = bf.Motion.oldload(old, sy.S, po, co, np.zeros(2)); F = F + L[sy.keep] / dt
        g = dem * sy.data('flux')[1]
        G = sv.Graph(sy, pr.Bs, pr.rs)
        ref, err, pm = sv.reference(pr, F[:, None], g[:, None], G.anchor, 2 if k % 8 == 0 else 1); ur = ref[:, 0]
        v = np.zeros(sy.nd); v[sy.keep] = ur
        gm = sv.Graph(sy, pr.Bs, pr.rs, 'face') if sy.bw else G
        p = pm[:, 0]
        top = np.where((sy.side() == 1) & (sy.area > 0.6))[0]; bot = np.where((sy.side() == -1) & (sy.area > 0.6))[0]
        ax = 1 - line[0]; a1, a2 = top[np.argmin(sy.cen[top, ax])], top[np.argmax(sy.cen[top, ax])]; b1, b2 = bot[np.argmin(sy.cen[bot, ax])], bot[np.argmax(sy.cen[bot, ax])]
        o = dict(k=k, t=t, l=l, sets=int(pr.ns), wl=float(min(sy.wl)), power=float(sy.F @ ur), diss=float(((sy.D @ ur) ** 2).sum()), dtop=float(p[3 * a1] - p[3 * a2]), dbot=float(p[3 * b1] - p[3 * b2]),
                 cross=float(p[3 * a1] - p[3 * b1]), refe=float(err[0]), refrow=pr.rows(ur, g)['mean'], umax=None if old.umax is None else old.umax[0], condS=G.cond, arms={})
        if k >= 0:
            try:
                Tr = sv.Tree(sy, pr.Bs, np.where(np.arange(3 * sy.nl) % 3 == 0, 1 / pr.rs, 1.0)); o['short'] = Tr.stat['short']
            except Exception as ex:
                Tr = None; o['tree_error'] = repr(ex)[:100]
            for a in ('tree', 'graph', 'gf'):
                if Tr is None or (a == 'gf' and not sy.bw):
                    continue
                q = G if a == 'graph' else gm
                if a != 'tree' and q.fail:
                    o['arms'][a] = dict(fail=q.fail); continue
                try:
                    st = (lambda g: Tr.once(pr.pj(g * pr.rs))) if a == 'tree' else q.T
                    u = st(g); u = u + st(g - sy.B @ u)
                    U, H = sv.loop(pr, F, g, u, Tr.cycle, Tr.onceT if a == 'tree' else (lambda x: q.Tt(x) / pr.rs), None if a == 'tree' else q.T, ur, limit=40)
                    fi = lambda key, tol: next((i for i, h in enumerate(H) if h[key] < tol), None)
                    o['arms'][a] = dict(wh=fi('whole', 1e-8), en8=fi('en', 1e-8), en=min(h['en'] for h in H), rows=H[-1]['mean'], whole=H[-1]['whole'], dp=float(sy.F @ U))
                except Exception as ex:
                    o['arms'][a] = dict(error=repr(ex)[:100])
        f.write(json.dumps(o) + '\n'); f.flush(); print(json.dumps(o), flush=True)
        po = sy.pose; co = bf.Motion.coefs(old, po, v)


main()
