"""python face.py OUT cases l,l.. forms : data by face against data by cell, judged by the energy error against a reference on cut rows.
Arms: fcyc (data, corrections and read by face, on the face functions), ftre (the same data; merge tree start, put-back by face), pot (potentials: products by face, data by cell), tree, graph (data by cell)."""
import json, sys, time
import numpy as np
import bf, sv
from t2d import pose, System


def solve(sy, o):
    pr = sv.Problem(sy); Phi, J = sy.faceflux(); N = np.zeros((sy.nl, len(J))); k = np.arange(len(J)); N[J[:, 0], k] = 1; N[J[:, 1], k] = -1
    G = sv.Graph(sy, pr.Bs, pr.rs); gf = sv.Graph(sy, pr.Bs, pr.rs, 'face'); im = G.im; cy = sv.Cycles(sy, Phi, J, G)
    cyf = sv.Cycles(sy, Phi, J, gf)
    Tr = sv.Tree(sy, pr.Bs, np.where(np.arange(3 * sy.nl) % 3 == 0, 1 / pr.rs, 1.0))
    ld = np.longdouble; g0 = sy.data('flux')[1]; lab = pr.lab
    left = max(abs(g0[::3][lab == s].sum()) for s in range(pr.ns)); o.update(sets=int(pr.ns), unrouted=float(left), n=sy.n, short=Tr.stat['short'], cut=Tr.stat['cut'])
    # unit flux as face numbers: carried along the tree of the largest weights, leaf to root
    rest = g0[::3].astype(ld).copy(); phi = np.zeros(len(J), ld)
    for i in cy.order[::-1]:
        if cy.up[i] is not None:
            a, q, sg = cy.up[i]; phi[q] = -sg * rest[i]; rest[a] += rest[i]
    v = np.random.default_rng(3).standard_normal(sy.n) / np.sqrt(sy.d)
    phis = np.stack([phi.astype(float), 0 * v[:len(J)], Phi @ v], 1) if len(J) <= sy.n else None
    gxy = np.stack([g0[im] * 0, g0[im] * 0, sy.B[im] @ v], 1); F0 = sy.F; Fs = np.stack([0 * F0, F0, 0 * F0], 1)
    ref, err, ndep, gam = sv.refcut(sy, Phi, cy, Fs, phis, gxy, im); o.update(ref=err.tolist(), dep=ndep, gam=gam, data={})
    R = np.linalg.norm(sy.D @ ref, axis=0); o['power'] = (R ** 2).tolist(); BTf = lambda p: Phi.T @ (p[J[:, 0] * 3] - p[J[:, 1] * 3]) + sy.B[im].T @ p[im]

    def BUf(u):
        r = sy.B @ u; r[::3] = N @ (Phi @ u); return r
    for i, dn in enumerate(('flux', 'load', 'white')):
        g = np.zeros(3 * sy.nl); g[::3] = N @ phis[:, i]; g[im] = gxy[:, i]; F = Fs[:, i]; q = o['data'][dn] = {}
        for a in ('fcyc', 'pot', 'treef', 'tree', 'graph'):
            try:
                kw = {}
                if a in ('fcyc', 'turn'):
                    u = cyf.start(phis[:, i], gxy[:, i]); u = u + cyf.start(phis[:, i] - Phi @ u, gxy[:, i] - sy.B[im] @ u); kw = dict(BT=BTf, BU=BUf, cy=cyf, sign=1.0 if a == 'turn' else -1.0); read = back = None; back = 1
                    B_ = BUf
                else:
                    B_ = BUf if a in ('pot', 'treef') else (lambda u: sy.B @ u)
                    if a in ('pot', 'treef'):
                        kw = dict(BT=BTf, BU=BUf)
                    m = gf if a == 'pot' else G
                    if a in ('graph',) and m.fail:
                        q[a] = dict(fail=m.fail); continue
                    if a in ('tree', 'treef'):
                        st = lambda g: Tr.once(pr.pj(g * pr.rs)); read = Tr.onceT; back = None
                    else:
                        st = m.T; back = m.T; read = lambda f, m=m: m.Tt(f) / pr.rs
                    u = st(g); u = u + st(g - B_(u))
                U, H = sv.loop(pr, F, g, u, Tr.cycle, read, back, ref[:, i], limit=40, stop=1e-9, **kw)
                e = [h['en'] for h in H]; w = next((k for k, h in enumerate(H) if h['whole'] < 1e-8), None)
                q[a] = dict(whole8=w, en8=next((k for k, x in enumerate(e) if x < 1e-8), None), en=e[w] if w is not None else e[-1], best=min(e), rows=H[w if w is not None else -1]['mean'],
                            facerows=float(abs(cy.cuts() @ (phis[:, i] - Phi @ U)).max()))
            except Exception as ex:
                q[a] = dict(error=repr(ex)[:120])
    return o


if __name__ == '__main__':
    with open(sys.argv[1], 'w') as f:
        for c in sys.argv[2].split(','):
            for l in map(float, sys.argv[3].split(',')):
                for fm in sys.argv[4].split(','):
                    k, w = c.split(':'); o = dict(kind=k, where=w, l=l, form=fm); t = time.time()
                    try:
                        b, r, ln, gp = pose(k, l, w); solve(System(bf.Mesh(8, 8, r), b, {'bw': 'BW', 'bwi': 'BWi', 'bn': 'bn', 'bnp': 'bnp', 'bnw': 'bnw', 'bnw2': 'bnw2', 'bnw2v': 'bnw2v'}[fm], ln), o)
                    except Exception as ex:
                        o['error'] = repr(ex)[:200]
                    o['sec'] = time.time() - t; f.write(json.dumps(o) + '\n'); f.flush()
                    print(k, w, '%.0e' % l, fm, o.get('error', ''), 'sets', o.get('sets'), 'dep', o.get('dep'), 'gam %.0e' % o.get('gam', 0), 'ref', ['%.0e' % x for x in o.get('ref', [])], 'left %.0e' % o.get('unrouted', 0))
                    for d, q in o.get('data', {}).items():
                        print('   %-5s' % d, ' | '.join('%s %s/%s e %.0e r %.0e f %.0e' % (a, r['whole8'], r['en8'], r['en'], r['rows'], r['facerows']) if 'whole8' in r else a + ' ' + str(r)[:60] for a, r in q.items()))
