"""python run4.py OUT NAME SET[/SET..] [MOST] : one scene in space, several sets of placement numbers; resistance (all motions) and mean velocities over the fluid of the lattice cells
and, where every set refines, of the half cells. SET: P5, P2, P1, oP5 (older rule), or P5*x: P5 with rho, gamma, eps times x, kappa times sqrt x, beta over sqrt x;  fit: the finest P5*x under MOST leaves"""
import sys, json, time, resource, traceback, numpy as np, scipy.linalg as sla
import parts, rule3
from union import URig, UDisc
N = lambda r, g, k, e, b=1.: dict(rho=r, gamma=g, kappa=k, eps=e, beta=b)
SETS = dict(F5=N(1.2, 1, 5, .25), G5=N(1.2, 1, 5, .5), P5c=N(1.2, 1, 5, 1.5), P5=N(1.2, 1, 5, 2, .7), P2=N(2, 2, 8, 3, .7), P1=N(3.2, 2, 12, 4, .5))
LIM = dict(H=1.)
def num(s):
    old = s[0] == 'o'; s = s.lstrip('ox'); n, _, x = s.partition('*'); q = dict(SETS[n]); x = float(x or 1)
    for k in ('rho', 'gamma', 'eps'): q[k] *= x
    q['kappa'] *= x**.5; q['beta'] /= x**.5; return q, old
def rot(k): q = np.linalg.qr(np.random.default_rng([251225, k]).standard_normal((3, 3)))[0]; q[:, 0] *= np.sign(np.linalg.det(q)); return q
Bx = lambda c, hs, R=np.eye(3): ('box', c, hs, np.asarray(R)); Cp = lambda p, q, r: ('capsule', p, q, r); Bl = lambda c, r: ('ball', c, r)
def local(R, o, L): return [('box', o + R @ np.array(c), hs, R) for _, c, hs, _ in L]
def ringed(a, w, t):
    """square plate, half side a, thickness t, square hole of side w: four boxes, each overlapping the next"""
    m, r = (a + w / 2) / 2, (a - w / 2) / 2; return [Bx([m, (w / 2 - a) / 2 + 0, 0], [r, (a + w / 2) / 2, t / 2]), Bx([-m, -(w / 2 - a) / 2, 0], [r, (a + w / 2) / 2, t / 2]), Bx([(a - w / 2) / 2, m, 0], [(a + w / 2) / 2, r, t / 2]), Bx([-(a - w / 2) / 2, -m, 0], [(a + w / 2) / 2, r, t / 2])], [(0, 2), (0, 3), (1, 2), (1, 3)]
def fork(a, w, t, d):
    """a block with a dead-end slot of width w, depth d; walls t thick"""
    return [Bx([0, 0, -d / 2 - t / 2 + .01], [w / 2 + t, a, t / 2 + .01]), Bx([w / 2 + t / 2, 0, 0], [t / 2, a, d / 2]), Bx([-w / 2 - t / 2, 0, 0], [t / 2, a, d / 2])], [(0, 1), (0, 2)]
o = np.array([.37, .21, .13]); I3 = np.eye(3)
def scenes():
    """name: (bodies as lists of shapes, pairs that touch in each body, cavity centre, radius, half size of the lattice)"""
    S = {}; C = (o, 3.7, 8.); u = rot(1)[:, 0]
    S['ball_wall_01'] = ([[Bl(o + 2.69 * u, 1.)]], [[]], *C); S['ball_wall_1'] = ([[Bl(o + 2.6 * u, 1.)]], [[]], *C)
    S['balls_01'] = ([[Bl(o - .805 * u, .8)], [Bl(o + .805 * u, .8)]], [[], []], *C)
    S['strand_line'] = ([[Cp([-.8, 0, 0], [1.3, 0, 0], .05)], [Bl([.2, 1., .0], .8)]], [[], []], *C)
    S['strand'] = ([[Cp(o - 1.1 * u, o + 1.1 * u, .08)]], [[]], *C)
    v = rot(2)[:, 1]; v = v - v @ u * u; v /= np.linalg.norm(v); w = np.cross(u, v)
    S['cross_rods'] = ([[Cp(o - 1.2 * u, o + 1.2 * u, .2)], [Cp(o + .45 * w - 1.2 * v, o + .45 * w + 1.2 * v, .2)]], [[], []], *C)
    S['rod_lying'] = ([[Cp([-.9, .2, -.4], [1.1, .2, -.4], .25)], [Bx([.1, .2, -1.2], [1.4, .8, .5])]], [[], []], *C)
    R = rot(3); S['box_ball'] = ([[Bx(o, [.9, .8, .4], R)], [Bl(o + R @ [.1, .1, 1.23], .8)]], [[], []], *C)
    S['slabs_1'] = ([[Bx(o, [.9, .7, .35], R)], [Bx(o + R @ [.2, 0, .8], [.9, .7, .35], R)]], [[], []], *C)
    S['slabs_05'] = ([[Bx(o, [.7, .5, .35], R)], [Bx(o + R @ [.1, 0, .75], [.7, .5, .35], R)]], [[], []], *C)
    S['slabs_lattice'] = ([[Bx([.3, .2, -.5], [.9, .7, .5])], [Bx([.5, .2, .6], [.9, .7, .5])]], [[], []], *C)
    a = .12; T = R @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); S['slabs_tilted'] = ([[Bx(o, [.9, .7, .35], R)], [Bx(o + R @ [.1, 0, .95], [.9, .7, .35], T)]], [[], []], *C)
    S['corner_wall'] = ([[Bx(o + [1.5, 1.0, .9], [.9, .7, .5], rot(4))]], [[]], *C)
    S['plate_lattice'] = ([[Bx([.2, .3, 0], [1.4, 1.2, .1])]], [[]], *C); S['plate'] = ([[Bx(o, [1.3, 1.1, .1], rot(5))]], [[]], *C)
    for n, (a, w, t) in dict(hole_4=(1.2, .4, .3), hole_2=(1.1, .2, .2)).items(): L, j = ringed(a, w, t); S[n] = ([local(rot(6), o, L)], [j], *C)
    L, j = ringed(1.2, .4, .3); S['hole_ball'] = ([local(rot(6), o - .5 * rot(6)[:, 2], L), [Bl(o + rot(6) @ [.2, .1, .5], .7)]], [j, []], *C)
    for n, w in dict(fork_3=.3, fork_15=.15).items(): L, j = fork(.8, w, .35, 1.2); S[n] = ([local(rot(7), o, L)], [j], *C)
    e = 3e-3; Q = np.linalg.qr(np.array([[1, e, -.7 * e], [-e, 1, .8 * e], [.7 * e, -.8 * e, 1]]))[0]; Q = Q * np.sign(np.diag(Q))          # faces a hair off the lattice planes: the cut code never closes on exactly parallel ones
    for k in ('rod_lying', 'slabs_lattice', 'plate_lattice'): S[k + '_q'] = ([[('box', q[1], q[2], Q) if q[0] == 'box' else q for q in L] for L in S[k][0]], *S[k][1:])
    W = lambda c, V, hz, R=I3: ('prism', c, hz, R, V); tri = lambda L, w: [(0., 0.), (L, -w / 2), (L, w / 2)]; B_ = lambda th: np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.]])
    Q = rot(8); S['wedge'] = ([[W(o - .5 * Q[:, 0], tri(1.4, .35), .7, Q)]], [[]], *C)                                    # free
    S['blade'] = ([[W(o - .5 * Q[:, 0], tri(1.4, .2), .6, Q)]], [[]], *C)
    S['wedge_block'] = ([[W(o + .1 * Q[:, 0], tri(1.2, .35), .6, Q)], [Bx(o - .5 * Q[:, 0], [.5, .8, .9], Q)]], [[], []], *C)          # tip .1 over a flat face
    S['wedge_near'] = ([[W(o + .15 * Q[:, 0], tri(.9, .6), .4, Q)], [Bl(o - .75 * Q[:, 0], .75)]], [[], []], *C)                  # tip .15 before a ball
    S['kite'] = ([[W(o, [(-.7, 0.), (0., -.2), (.7, 0.), (0., .2)], .5, Q)]], [[]], *C)                                  # two tips
    S['lying2'] = ([[W(o, np.array(tri(1., .35)) @ B_(.25)[:2, :2].T, .35, Q)], [Bx(o + Q @ [.5, -.45, 0], [.7, .3, .5], Q)]], [[], []], *C)
    S['tips2'] = ([[W(o + .075 * Q[:, 0], tri(.8, .35), .35, Q)], [W(o - .075 * Q[:, 0], tri(.8, .35), .35, Q @ np.diag([-1., -1., 1.]))]], [[], []], *C)
    S['lying'] = ([[W(o, np.array(tri(1.4, .3)) @ B_(.25)[:2, :2].T, .6, Q)], [Bx(o + Q @ [.7, -.42, 0], [1., .3, .9], Q)]], [[], []], *C)       # lying at a small angle over a face
    S['tip_tip'] = ([[W(o + .05 * Q[:, 0], tri(1.1, .35), .6, Q)], [W(o - .05 * Q[:, 0], tri(1.1, .35), .5, Q @ np.diag([-1., -1., 1.]))]], [[], []], *C)
    z = json.load(open('poses.json'))
    for k in ('p045', 'p090', 'p136', 'p179', 'p221', 'p264', 'p080', 'p056', 'p092'):
        q = z[k]; S[k] = ([[Bx(w['c'], w['half'], w['R']) if w['kind'] == 'box' else Cp(w['p'], w['q'], w['r']) if w['kind'] == 'capsule' else Bl(w['c'], w['axes'][0]) for w in b['parts']] for b in q['bodies']], [[(i, j) for i in range(len(b['parts'])) for j in range(i)] for b in q['bodies']], q['cavity']['c'], q['cavity']['r'], 8.)
    return S
def build(name):
    B, J, oc, rc, half = scenes()[name]; bodies, sh, body, join = [], [], [], []; z = json.load(open('poses.json')).get(name)
    for b, (L, j) in enumerate(zip(B, J)):
        n0 = len(sh); join += [(n0 + a, n0 + c) for a, c in j]; P = []
        for s in L:
            c = np.array(s[1], float)
            if s[0] == 'ball': P.append(parts.Ellipsoid(c, s[2])); sh.append(rule3.Ball(c, s[2]))
            elif s[0] == 'box': P.append(parts.Box(c, s[2], s[3])); sh.append(rule3.Box(c, s[2], s[3]))
            elif s[0] == 'prism': P.append(parts.Prism(c, s[4], s[2], s[3])); sh.append(rule3.Prism(c, s[4], s[2], s[3]))
            else: P.append(parts.Capsule(c, np.array(s[2], float), s[3])); sh.append(rule3.Capsule(c, s[2], s[3]))
            body.append(b)
        m = np.mean([p.c if hasattr(p, 'c') else np.zeros(3) for p in P], 0) if len(P) > 1 else (np.array(L[0][1], float) + L[0][2]) / 2 if L[0][0] == 'capsule' else np.array(L[0][1], float)
        bodies.append(parts.Body(P, *(z['bodies'][b]['centre'], z['bodies'][b]['length']) if z else (m, 1.)))
    sh.append(rule3.Ball(oc, rc, -1)); return bodies, (sh, dict(body=body + [99], join=join)), parts.Ellipsoid(np.array(oc, float), rc), half
def cells(name, st, most):
    b, (sh, kw), cav, half = build(name); go = [st] if st != 'fit' else ['P5*%g' % x for x in (6, 5, 4, 3.3, 2.7, 2.2, 1.8, 1.5, 1.35, 1.25)]
    for s in go:
        n, old = num(s); r = rule3.Rule(sh, n, own=not old, edge=not old, tip=s[0] not in 'ox', sp=.25, **kw); S, c = rule3.tree(r, np.full(3, -half), 1., int(2 * half), most=6 * most)
        if c is not None and c <= most: break
    f = rule3.Rule(sh, num('P5')[0], sp=.12, **kw); f.S = f.S * 1.25; f.classes(); m = rule3.mark(f, S, np.full(3, -half), 1., int(2 * half)); return b, cav, half, s, S, c, m
def solve(name, st, most):
    from levels import Solver
    from loop import Sys
    from graph import Graph
    from gcg import loop
    t0 = time.time(); b, cav, half, s, S, c, m = cells(name, st, most); rec = dict(case=name, set=st, used=s, counted=c, mark5=m, levels=len(S))
    if c is None or c > most: rec['error'] = 'too many leaves'; return rec, None
    rig = URig(b, cav, S, 1., half); dc = UDisc(rig); rec['leaves'] = len(dc.leaves); print(rec, flush=True); Q = []; nt = rig.nt
    for lf in dc.leaves:                                     # mean-velocity rows: v = w (lattice and own functions) + lift
        P, W = lf.q; cf = dc.cell(lf.k, lf.I); gsh, gow = dc.gather(lf.k, lf.I); w, _, qs, _, _ = rig.fields(P); f = np.concatenate([rule3_lat(lf, P)[:, cf.sh], cf.own_eval(P)], 1); a = (w * W) @ f; row = {}
        for i, g in enumerate(gsh):
            for k, x in g: row[k] = row.get(k, 0.) + x * a[i]
        for i, k in enumerate(gow): row[k] = row.get(k, 0.) + a[len(gsh) + i]
        Q.append((row, np.concatenate([np.einsum('n,nct->ct', W * qs[:, j], rig.V(P, j)) for j in range(rig.nb)], 1)))
    dc.assemble(); rec.update(unknowns=dc.n, closure=float(dc.closure)); rig.faces.clear(); sv = Solver(dc, log=lambda *x: None); Sy = Sys(sv); gr = Graph(dc, Sy.B); dc.cf.clear(); dc.boxes.clear()
    q, U = loop(Sy, dc.F, dc.G, 80, start=gr.start, read=gr.read, pj=gr.pj, back=gr.T); DU, x = Sy.l.Dx(U), dc.F.T @ U; R = dc.D0 - x - x.T + DU.T @ DU; id_ = {k: i for i, k in enumerate(dc.keys)}; M = {}
    for lf, (row, L) in zip(dc.leaves, Q):
        i = np.array([id_[k] for k in row]); a = np.array(list(row.values())); v = np.einsum('n,nct->ct', a, U[i[:, None] * 3 + np.arange(3)]) + L
        for q2 in ([1] if lf.k == 0 else [1, 2]):
            key = (q2, *np.floor((lf.x0 + .5 * lf.h) * q2 + 1e-12).astype(int).tolist()); z = M.setdefault(key, [0., np.zeros((3, nt))]); z[0] += lf.vol; z[1] = z[1] + v
    rec.update(R=R.tolist(), steps=q['steps'], rows=q['rows_stop'], whole=q['history'][-1][0], seconds=round(time.time() - t0, 1), peak=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); return rec, M
def rule3_lat(lf, P):
    from disc import lattice_eval
    return lattice_eval(lf.x0, lf.h, P)
def gen(K, R): S = .5 * (R + R.T); e = sla.eigh(.5 * (K + K.T), S, eigvals_only=True) - 1; return [float(e[0]), float(e[-1])]
def compare(Z):
    r0, M0 = Z[-1]; R0 = np.array(r0['R']); n = len(R0); t = np.array([k for k in range(n) if k % 6 < 3])
    for r, M in Z[:-1]:
        K = np.array(r['R']); r['eF'], r['eall'] = gen(K[np.ix_(t, t)], R0[np.ix_(t, t)]), gen(K, R0)
        for q in (1, 2):
            worst = (0., None); E = []
            for k in M0:
                if k[0] != q or k not in M: continue
                a, b = M[k], M0[k]
                if b[0] < 1e-2 / q**3: continue
                x, y = a[1] / a[0], b[1] / b[0]; e = float((np.linalg.norm(x - y, axis=0) / np.maximum(np.linalg.norm(y, axis=0), 1.))[t].max()); E.append(e)
                if e > worst[0]: worst = (e, [k, round(b[0] * q**3, 4)])
            r['v%d' % (q - 1)], r['v%dat' % (q - 1)], r['v%dn' % (q - 1)] = worst[0], worst[1], len(E)
if __name__ == '__main__':
    out, name, sets = sys.argv[1:4]; most = float(sys.argv[4]) if len(sys.argv) > 4 else 16000; Z = []; rec = dict(name=name, runs=[])
    if sets == 'count':
        for st in ('P5', 'xP5', 'P5c', 'P2'): q = cells(name, st, 16000); print(name, st, q[3], q[5], 'mark', q[6], flush=True)
        sys.exit()
    for st in sets.split('/'):
        try: r, M = solve(name, st, most)
        except Exception as e: r, M = dict(set=st, error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-600:]), None
        rec['runs'].append(r); print({k: v for k, v in r.items() if k != 'R'}, flush=True)
        if M is not None: Z.append((r, M))
    if len(Z) > 1: compare(Z)                               # truth: the last set that ran
    open(out, 'a').write(json.dumps(rec) + '\n')
    for r in rec['runs']: print(name, {k: v for k, v in r.items() if k in ('set', 'used', 'leaves', 'mark5', 'steps', 'eF', 'eall', 'v0', 'v0at', 'v1', 'peak', 'seconds', 'error')}, flush=True)
