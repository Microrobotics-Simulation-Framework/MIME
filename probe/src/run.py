"""run.py OUT ID[+ID..] : one ellipsoid or ball in a ball vessel, drag matrix by two assemblies (flux rows by cell; by face), direct solves. env RULE=true|quick, FORMS=cell,face, HC lattice size"""
import sys, os, json, time, types, resource, traceback
import numpy as np, scipy.sparse as sp
import copy, parts, disc, levels, graph, own2, own3
from facemap import FaceMap
from geom import Rig
from gwdisc import WDisc


class Wet(WDisc):
    """the leaves of the first assembly, cut once"""

    def __init__(s, rig, d):
        s.old = d
        super().__init__(rig, 'wet')

    def find_leaves(s): s.leaves, s.drywet, s.leafid = [copy.copy(l) for l in s.old.leaves], s.old.drywet, s.old.leafid


class R1(Rig):
    beta = 0.0

    def mu(s, X): return np.ones(len(X))

    def rho(s, X): return np.ones(len(X))


def rig(c):
    E = lambda p: parts.Ellipsoid(p['c'], p['axes'], np.array(p['R']))
    return R1([parts.Body([E(p) for p in b['parts']], b['centre'], b['length']) for b in c['bodies']], parts.Ellipsoid(c['cavity']['c'], c['cavity']['r']), c['mid'], float(os.environ.get('HC', 1)), c['L'], 3.0)


def cell(dc):
    levels.KCUT = 1e-14; l = levels.leaf_level(dc); B = l.G.tocsr(); gs = graph.Graph(dc, B)
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)]); j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n)); D.eliminate_zeros(); nl = len(dc.leaves)
    _, _, E, h = own2.solve(D, B, dc.F, gs.pj(gs.pj(dc.G)), dc.D0, 4 * np.setdiff1d(np.arange(nl), gs.keep), np.repeat(np.arange(nl), np.diff(l.off)))
    return np.asarray(E, float), {k: float(h[k]) for k in ('last', 'rows', 'ru')}


def face(Y):
    levels.KCUT = 1e-12; P = FaceMap(Y); y, _ = P.fo.route(Y.net); A, nl = Y.sparse_root(), Y.nl; off = np.cumsum([0] + [len(d) for d in Y.D]); inc = Y.Inc.tocsc(); inc.sort_indices()
    e, g = inc.indices.reshape(-1, 2), inc.data.reshape(-1, 2); e = np.where(g[:, :1] > 0, e, e[:, ::-1])
    sy = types.SimpleNamespace(n=Y.n, m=Y.F.shape[0], nl=nl, F=Y.F.tocsr(), ends=e, Bm=Y.Bm.tocsr(), di=1 / Y.kd, leaf=np.repeat(np.arange(nl), np.diff(off)))
    _, _, E, h = own3.solve(sy, A.copy(), Y.load, y, Y.gm, Y.D0); return np.asarray(E, float), {k: float(h[k]) for k in ('last', 'rows', 'ru')}


if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); P = json.load(open('poses.json')); forms = os.environ.get('FORMS', 'face').split(','); rl = 'true' if parts.TRUE else 'quick'
    for nm in sys.argv[2].split('+'):
        t0 = time.time(); r = rig(P[nm]); o = dict(case=nm, rule=rl, hc=os.environ.get('HC', '1')); D = {}
        try:
            parts.WORK[:] = [0, 0]; dc = disc.Disc(r); Y = Wet(r, dc) if 'face' in forms else None; (dc.assemble() if 'cell' in forms else Y.assemble()); o['t_asm'] = time.time() - t0; o['work'] = list(parts.WORK); z = dc if 'cell' in forms else Y; o.update(n=z.n, leaves=len(dc.leaves))
            if Y is not None and 'cell' in forms: Y.assemble()
            for f, g in (('cell', lambda: cell(dc)), ('face', lambda: face(Y))):
                if f in forms: D[f], i = g(); o[f] = dict(i, D=D[f].tolist())
        except Exception as x: traceback.print_exc(); o['fail'] = repr(x)[:300]
        o['seconds'] = time.time() - t0; o['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        json.dump(o, open('%s/%s_%s_%s.json' % (out, nm, rl, o['hc']), 'w')); print(nm, rl, {k: np.round(np.diag(v), 4).tolist() for k, v in D.items()}, {f: o[f]['last'] for f in D}, 'n', o.get('n'), 'work', o.get('work'), 'asm %.0f s, all %.0f s, %.1f GiB' % (o.get('t_asm', 0), o['seconds'], o['peak'] / 2**30), o.get('fail', ''), flush=True)
