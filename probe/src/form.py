"""static solves of a 2-D cut-cell flow solver with closed-form film lifts: several forms from one lattice.

Every rigid body has a divergence-free lift for its three motions (curl of a blended stream function) and one flux function (the
blend itself): its coefficient is the constant of the stream function on that body.  Row sets: 'plain' (1, x, y a piece) and
'weighted' (1, x, y times 1 / G^2, G the local gap sum made of the solver's own potentials).  'gauge': the lattice part is orthogonal, in the
energy, to the film functions whose coefficients are free.

arms:  a  old lift, plain;  L  film lift + flux, plain;  Lo  L + gauge;  PW  old lift, weighted;  W  film lift + flux, weighted;  Wo  W + gauge;
Wd  old lift + (film - old) free + flux, weighted;  Wdo  Wd + gauge;  D  as Wd with plain rows;  Od  D + gauge;  b, d  the earlier forms with ring pressures;
PM, M, Md, Mr, Mdr  as PW, W, Wd, Wr, Wdr with rows 1, x / G^2, y / G^2: the plain mean row is kept.
X, Xd, Xr, Xdr  the same with four rows, 1 and (1, x, y) / G^2: a diagnostic.
Hd  old lift, free film functions, rows 1, xt, yt from the piece's own film equation, volume term in the energy; hd without that term; Pd plain rows with it; ..dr with the ring; ..n film lift in place of the old.
Wf, Wdf  W, Wd + the ring pressures of the flux functions alone (one a body);  Wr, Wdr  + all four a body."""
import sys, json, time, traceback, resource, numpy as np, scipy.sparse as sp
import model as M, space as SP, filmlift as FL, pbox, filmx
from solve import System, rowdiag
from front import cell_elements, cell_centres

OPT = {**M.OPT, 'K_max': 0, 'rho': 6.4, 'pad': 1, 'see': 6., 'ring': 1, 'sets': 'pwmxhHP', 'quint': 0}
SY = np.array([[1., 0, 0, 0], [0, .5, .5, 0], [0, .5, .5, 0], [0, 0, 0, 1.]])


def leaf_of(o):
    lf = np.repeat(o.gl, np.diff(o.gp)); return lf[o.r[0]][np.unique(o.r[1], return_index=True)[1]]


def gapsum(F):
    """1 / G at every point from the potential and the shares"""
    P, sh = np.where(np.isinf(F[0]), 0., F[0]), F[2]
    return .5 * P * (sh * (1 - sh)).sum(1)


def weighted_rows(o, pb, iG, mean=False):
    """rows (1, x, y) / G^2 of every piece over the volume; mean: rows 1, x / G^2, y / G^2, x and y about the centre weighted by 1 / G^4"""
    r, n, nr = o.r[1], o.n, pb.nr; q = iG * iG; q = q / np.maximum.reduceat(q[np.argsort(r, kind='stable')], np.r_[0, np.cumsum(np.bincount(r, minlength=nr))[:-1]])[r]
    t = (o.X - pb.a[r]) / pb.l[r]; w = o.W * q * q; m = np.stack([np.bincount(r, w * t[:, k], nr) / np.bincount(r, w, nr) for k in (0, 1)], 1); z = t - m[r]
    b = np.stack([np.ones(len(r)) if mean else q, q * z[:, 0], q * z[:, 1]]); srt = np.argsort(r, kind='stable'); gb = np.repeat(np.arange(len(o.gl)), np.diff(o.gp)); ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=nr))]
    I, J, Z = SP._rows2(o.gp, o.dp, o.bp, o.D, o.Gx, o.Gy, ptr, srt, gb[srt], np.ascontiguousarray((b * o.W)[:, srt]), n)
    dv = o.dT[:, 0, 0] + o.dT[:, 1, 1]; BU = np.zeros((nr, 3, dv.shape[1]))
    for k in range(3): np.add.at(BU[:, k], r, (o.W * b[k])[:, None] * dv)
    B = sp.csr_matrix((Z, (I, J)), (3 * nr, 2 * n)); B.eliminate_zeros(); return B, BU.reshape(3 * nr, -1), b


def ring_rows(films, o, W, X, n2, n0, nU, bas):
    """the earlier form's rows: film pressures without their part in the piece's own rows (basis bas); the flux pressures first in the order"""
    qi, ri, _, nrow = o.r; nr = films.nr; P = films.pressure(X)[qi]; P = P[:, list(range(3 * nr, 4 * nr)) + list(range(3 * nr))]; w = W[qi]; b_ = np.nan_to_num(bas / np.sqrt(np.stack([np.bincount(ri, w * b * b, nrow) for b in bas]))[:, ri])
    iG = np.linalg.pinv(np.stack([[np.bincount(ri, w * b * c, nrow) for c in b_] for b in b_]).transpose(2, 0, 1), rcond=1e-13, hermitian=True)
    for _ in range(2):
        q = np.einsum('rab,bkr->akr', iG, np.stack([[np.bincount(ri, w * b * P[:, k], nrow) for k in range(P.shape[1])] for b in b_])); P = P - sum(b_[a][:, None] * q[a].T[ri] for a in range(len(b_)))
    P /= np.maximum(np.sqrt((w[:, None] * P * P).sum(0)), 1e-300); P = np.linalg.qr(np.sqrt(w)[:, None] * P)[0] / np.sqrt(np.where(w > 0, w, 1))[:, None]
    full = np.zeros((len(W), P.shape[1])); full[qi] = P; C = np.stack([o.tgrad(full[:, j, None, None] * np.eye(2)[None]) for j in range(P.shape[1])], 1); C[n2 + n0:] = 0; return C


def setup(s, opt):
    g = s.geom(); C = s.cells(ext=(s.lo - opt['pad'], s.hi + opt['pad'])); tr = SP.Tree(C, opt['h']); films = FL.Films(s, g)
    SP.SEE = [np.concatenate([q.Me for q in films.ring]), opt['see'] * np.concatenate([np.r_[l, l[-1]] for l in (np.diff(q.s) for q in films.ring)])]; return g, tr, films


def add_lifts(s, films, o, X, W, kind='cubic'):
    """film lifts behind the old ones, each motion's constant set by its own energy (the same span, less rounding)"""
    nr = s.nr; U, D = films.lift(X, kind); q = np.einsum('ab,qbl->qal', SY, D.reshape(len(W), 4, -1)); q = (q * np.sqrt(W)[:, None, None]).reshape(-1, 4 * nr)
    fx, mo = [4 * i + 3 for i in range(nr)], [i for i in range(4 * nr) if i % 4 < 3]; z = np.sqrt((q[:, fx] ** 2).sum(0)); al = -np.linalg.lstsq(q[:, fx] / z, q[:, mo], rcond=None)[0] / z[:, None]
    for a_ in (U, D): a_[..., mo] += a_[..., fx] @ al
    o.T, o.dT = np.concatenate([o.T, U], 2), np.concatenate([o.dT, D], 3); o.nU = o.T.shape[2]


def solve(case, pose, **kw):
    opt = {**OPT, **kw}; t0 = time.time(); SP.WAY, SP.ARM, SP.ZERO, SP.FILMQ, SP.HOOK = (4, 3, 1), 'B0', 1, 1, None
    s = M.Scene(case, pose, opt); g, tr, films = setup(s, opt); nr = s.nr
    X, W, leaf, mat, F = SP.quadrature(tr, g, opt['qtol'], int(opt['ng'])); o = s.ops(tr, g, X, W, leaf, mat, F); X, W = o.X, o.W; F = o.F
    B, _, pb = M.o_rows(s, tr, g, o, np.zeros(len(W), int)); n2 = 2 * tr.n; B = B.tocsr(); n0 = o.nU; add_lifts(s, films, o, X, W, 'quintic' if opt['quint'] else 'cubic'); nU = o.nU
    sets = dict(p=sp.hstack([B, sp.csr_matrix((B.shape[0], nU - n0))], format='csr'))
    Bw, Uw, bw = weighted_rows(o, pb, gapsum(F)); Uw[:, n0:] = 0.; sets['w'] = sp.hstack([Bw, sp.csr_matrix(Uw)], format='csr')
    Bw, Uw, bm = weighted_rows(o, pb, gapsum(F), True); Uw[:, n0:] = 0.; keepm = np.repeat([[1., 0., 0.]], pb.nr, 0).ravel(); net = sets['p'][::3].copy()
    sets['m'] = (sp.diags(keepm) @ sets['p'] + sp.diags(1 - keepm) @ sp.hstack([Bw, sp.csr_matrix(Uw)], format='csr')).tocsr()      # the mean row as in the plain set (by faces)
    pick = lambda c, k: sp.csr_matrix((np.ones(pb.nr), (4 * np.arange(pb.nr) + k, 3 * np.arange(pb.nr) + c)), (4 * pb.nr, 3 * pb.nr))      # diagnostic set x: the plain mean row and the three weighted ones
    sets['x'] = (pick(0, 0) @ sets['p'] + sum(pick(c, c + 1) @ sets['w'] for c in range(3))).tocsr(); bx = np.concatenate([o.r[2][:1], bw])
    if 'H' in opt['sets'] or 'h' in opt['sets']:                         # rows 1, xt, yt
        Gp = filmx.gap_and_slope(F)[0]; tx = time.time(); Qx, rec_bits = filmx.local_xy(o, pb, g, Gp); Bw, Uw, bh = filmx.film_rows(o, pb, Qx); Uw[:, n0:] = 0.; tx = time.time() - tx
        sets['h'] = (sp.diags(keepm) @ sets['p'] + sp.diags(1 - keepm) @ sp.hstack([Bw, sp.csr_matrix(Uw)], format='csr')).tocsr()
    dT = o.dT.reshape(len(W), 4, nU); st = opt['mu'] * np.einsum('ab,qbl->qal', M.FL, dT); raw = np.einsum('q,qak,qal->kl', W, dT, st)
    Cg = np.stack([o.tgrad(st[:, :, j].reshape(-1, 2, 2)) for j in range(nU)], 1); Cg[n2:] = 0.                 # a(lift j, lattice function i)
    Cring = {q: ring_rows(films, o, W, X, n2, n0, nU, b_) for q, b_ in (('p', o.r[2]), ('w', bw), ('m', bm), ('x', bx))}
    if 'h' in sets: Cring['h'] = ring_rows(films, o, W, X, n2, n0, nU, bh)
    kap = opt['mu'] * filmx.kappa(F, opt['h']); TT = np.zeros((4, 4)); TT[np.ix_([0, 3], [0, 3])] = 1.; fr = np.ones(n2 + nU, bool); fr[n2:] = False; mu = np.full(len(W), opt['mu'])
    e = np.eye(nU); mo = [n0 + 4 * i + j for i in range(nr) for j in range(3)]; old, new, sf = e[:, :3 * nr], e[:, mo], e[:, [n0 + 4 * i + 3 for i in range(nr)]]; dn = np.c_[new - old, sf]
    use = [j for j in range(nU) if j != n0 - 1]; Cg = Cg[:, use]; cu = np.sqrt(np.diag(raw)[use]); Cg = Cg / cu; iu = np.zeros((nU, len(use))); iu[use, range(len(use))] = cu        # Cg @ iu.T @ v: the gauge condition of the combination v
    Q = np.kron(np.eye(nr), np.block([[s.f.Q, np.zeros((2, 1))], [np.zeros((1, 2)), 1]])); R, rec = {}, dict(points=len(W), cells=len(tr.lev), levels=int(tr.K), least_new={}, rows_met={}, net={}, steps={}, stop={}, pivot={}); t1 = time.time()
    for name in opt['sets']:
        vol = name in 'PH'; base = name.lower() if vol else name; visc = M.dev(mu) + (kap[:, None, None] * TT if vol else 0.)      # capital: with the volume term
        B = sets[base]; el = cell_elements(o, 0 * W, visc); nq = 4 if base == 'x' else 3; T, rl = pbox.metric(B, rowdiag(el[0], n2 + nU), fr, B.shape[0] // nq, nq); m = np.ones(B.shape[0]); B = T @ B; rec['least_row_' + name] = rl
        S = System(None, B, m, free=fr, rows=el, q=nq); S.xr = cell_centres(tr, leaf_of(o)); a0 = np.zeros((n2 + nU, nU)); a0[n2:] = e; keep = (o.V, o.Gx, o.Gy, o.D)
        S.spd(np.zeros((B.shape[0], n0 - 1)), a0[:, :n0 - 1], None, r=opt['r'], stop=opt['stop'], rows=el); st0 = int(S.iters)
        C = np.c_[Cg, Cring[base]]; k, kg = C.shape[1], Cg.shape[1]; f = np.zeros((n2 + nU, nU + k)); f[:n2, nU:] = C[:n2]
        a, p = S.spd(np.zeros((B.shape[0], nU + k)), np.c_[a0, np.zeros((n2 + nU, k))], f, r=opt['r'], stop=opt['stop'], rows=el, unit=np.r_[np.zeros(nU), np.ones(k)])
        rec['steps'][name] = [st0, int(S.iters)]; rec['stop'][name] = bool(S.ok); rec['pivot'][name] = float(S.least); K = -S.react[n2:, :nU]; K = .5 * (K + K.T); V, Z = C.T @ a[:, :nU], C.T @ a[:, nU:]; Z = .5 * (Z + Z.T)

        def arm(tag, fix, free, con=None):
            """con: columns of lift combinations (gauge) or a slice of ring rows"""
            Kt = K; E = np.zeros((k, 0)); Y = np.zeros((0, nU))
            if con is not None:
                E = np.eye(k)[:, kg:kg + (nr if con == 'flux' else 4 * nr)] if isinstance(con, str) else np.r_[iu.T @ con, np.zeros((k - kg, con.shape[1]))]; E = E / np.sqrt((E * E).sum(0)); z = E.T @ Z @ E; v = E.T @ V; sc = 1 / np.sqrt(np.diag(z)); Y = sc[:, None] * np.linalg.solve(z * sc[:, None] * sc, sc[:, None] * v); Kt = K + v.T @ Y; Kt = .5 * (Kt + Kt.T)
            c = fix
            if free is not None:
                sc = 1 / np.sqrt(np.diag(free.T @ raw @ free)); Fr = (free.T @ Kt @ free) * sc[:, None] * sc; c = fix - free @ (sc[:, None] * np.linalg.solve(Fr, sc[:, None] * (free.T @ Kt @ fix))); rec['least_new'][tag] = float(np.linalg.eigvalsh(Fr)[0])
            A = c.T @ Kt @ c; R[tag] = Q @ (.5 * (A + A.T)) @ Q.T; u = a[:, :nU] @ c - a[:, nU:] @ (E @ (Y @ c)); en = np.sqrt(np.maximum(np.diag(A), 1e-300)); rec['rows_met'][tag] = float((abs(B @ u) / en).max()); rec['net'][tag] = float(abs(net @ u)[:, [i for i in range(fix.shape[1]) if i % 3 < 2]].max() / opt['h']); return u, c
        if name == 'p':
            arm('a', old, None); arm('L', new, sf); arm('Lo', new, sf, sf); arm('D', old, dn); arm('Od', old, dn, dn)
            arm('b', new, sf, 'ring'); arm('d', old, dn, 'ring')
        elif name == 'm': arm('PM', old, None); arm('M', new, sf); arm('Md', old, dn); arm('Mr', new, sf, 'ring'); arm('Mdr', old, dn, 'ring')
        elif name in 'hHP': arm(name + 'n', new, sf); arm(name + 'd', old, dn); arm(name + 'dr', old, dn, 'ring')
        elif name == 'x': arm('X', new, sf); arm('Xd', old, dn); arm('Xr', new, sf, 'ring'); arm('Xdr', old, dn, 'ring')
        else: arm('PW', old, None); arm('W', new, sf); arm('Wo', new, sf, sf); arm('Wd', old, dn); arm('Wdo', old, dn, dn); arm('Wf', new, sf, 'flux'); arm('Wr', new, sf, 'ring'); arm('Wdf', old, dn, 'flux'); arm('Wdr', old, dn, 'ring')
        rec['unknowns'], rec['rows'] = int(len(S.i)), int(len(S.k)); S.free()
    c = new - sf @ np.linalg.solve(sf.T @ raw @ sf, sf.T @ raw @ new); R['la'] = Q @ (c.T @ raw @ c) @ Q.T
    rec['bits'] = rec_bits if 'h' in sets else 0; rec['t_local'] = round(tx, 1) if 'h' in sets else 0
    rec.update(R={q: v.tolist() for q, v in R.items()}, ring_gap=[r.gmin for r in films.ring], peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), seconds=[round(t1 - t0, 1), round(time.time() - t1, 1)]); return R, rec


if __name__ == '__main__':
    import cases
    out, name, i, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for j in cases.SETS[name]()[i::n]:
        r = dict(j)
        try: r.update(solve(cases.build(j), tuple(j['pose']), **j['kw'])[1])
        except Exception as e_: r.update(error=repr(e_)[:200], tb=traceback.format_exc(limit=-3)[-600:])
        open(out, 'a').write(json.dumps(r) + '\n'); z = r.get('R', {})
        print(j['tag'], j['kind'], j['gap'], j['kw'], {q: ['%.6g' % v[a][a] for a in (0, 1, 2)] for q, v in z.items()}, *[r.get(q) for q in ('steps', 'stop', 'least_new', 'rows_met', 'peak_GB', 'seconds', 'error', 'tb')], flush=True)
