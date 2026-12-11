"""ports (v05, wave 84): data ports of M's closed duct for the feasibility contract (engine.contract.deliver).

`box_walls(G)`: M's walls as one port: its data dofs, a per-dof normal field (each node's incident box faces' outward normals
summed, so a uniform normal velocity c gives the facet rule's flux c x area on every facet: the 'uniform' arm), and its facets
(each wall face of a Q2 cell: its 9 nodes, outward normal, rectangle).

`flux_estimate(port, field, ng)`: the port's own error estimate for a sampled field (amendment 4): per facet, the facet rule the
discrete flux uses (the Q2 interpolant integrated exactly: product Simpson on the flat rectangle) against Gauss ng x ng on the
field itself; returns per column the sum over facets of |Simpson - Gauss| (the sampled field's quadrature error), the Gauss
total and the Simpson total. The port's target flux is declared by its structure (`target`): a closed wall around rigid bodies in
an incompressible fluid carries zero net flux.

Why the least-norm change is the build and not a facet construction (derived, v05): making each facet's interpolated flux equal
the field's facet flux (e.g. through the facet-centre node, which no other wall facet shares) needs ng^2 field evaluations a
facet and is compatible only to the facet rule's own error, not by construction. Exactness by construction would need the field's
vector potential (edge circulations cancel in pairs). The least-norm change is one dot product and one update on the port's dofs
and is exact to rounding. So no cheaper exact construction exists here; the facet quadrature serves as the port's error estimate.

hrd (wave 84): **a port's data are made compatible by the port's own declared rule, inside the contract's step.** A port is a
dict with 'mask' (its data dofs) and 'rule' (RULES; box_walls declares 'least_norm'), and may carry 'target' (its declared net
flux, 0 for a closed wall), 'normal' (for 'uniform'), 'estimate' (its own error estimate of the data's flux per column, in the
field's flux units, e.g. flux_estimate's) and 'scale' (B's flux per unit of the field's). `receive(ports, B, fr, spaces, zd)` is
called by contract.held_solve before the check on every held solve: it applies each port's rule (`deliver_rule`, the arithmetic
of v05's contract.deliver, moved here unchanged; contract.deliver now calls it) and returns the data and a record of the size of
every correction, which the step's record carries (rec['port_data']) into every read-out. The functionals are the structural
ones (declare_nulls with no hold): compatibility is a property of B and the sealed component, and a hold never enters it (lead84's
lifting hold lifts cv, and would otherwise leave nothing to deliver through). Rules:
- 'least_norm' (the build): delta = -f_p (phi - target) / |f_p|^2 on the port's dofs, exact to rounding;
- 'uniform' (an arm): one normal velocity on the port's facets;
- 'uncorrected' (the control arm, named): the data pass unchanged; the record still says what the build would move, and the
  contract's check then judges the data as given (it stops on a net flux above its floor).
A bare mask in held_solve's ports is not a port: it is named for the check's report only, and the record says so."""
import numpy as np
import numpy.polynomial.legendre as npl

SIMPSON = np.array([1.0, 4.0, 1.0]) / 6.0
RULES = ('least_norm', 'uniform', 'uncorrected')     # hrd: a port's declared compatibility rules (the build, an arm, the control)


def box_walls(G, rule='least_norm'):
    if rule not in RULES:
        raise ValueError('a port\'s rule is one of %r, not %r' % (RULES, rule))
    M = G.M; X = M.X; lo, hi = X.min(0), X.max(0); nM = M.nn
    on = [(np.abs(X[:, d] - (lo[d] if s < 0 else hi[d])) == 0.0, d, s) for d in range(3) for s in (-1, 1)]
    nu = np.zeros((nM, 3))
    for msk, d, s in on:
        nu[msk, d] += s
    wall = M.wall.copy(); mask = np.zeros(3 * G.nsc, bool); mask[(3 * np.nonzero(wall)[0][:, None] + np.arange(3)).ravel()] = True
    normal = np.zeros(3 * G.nsc); normal[:3 * nM] = nu.ravel()
    facets = []
    a3 = np.arange(3)
    for d in range(3):
        for s in (-1, 1):
            k = 0 if s < 0 else 2
            cells = np.nonzero((M.lo[:, d] == lo[d]) if s < 0 else (M.hi[:, d] == hi[d]))[0]
            e1, e2 = [x for x in range(3) if x != d]
            idx = np.zeros((3, 3), int)
            for i in a3:
                for j in a3:
                    t = [0, 0, 0]; t[d] = k; t[e1] = i; t[e2] = j; idx[i, j] = 9 * t[0] + 3 * t[1] + t[2]
            for c in cells:
                facets.append(dict(nodes=M.vn[c][idx], d=d, s=s, e=(e1, e2), lo=M.lo[c].copy(), hi=M.hi[c].copy()))
    return dict(mask=mask, normal=normal, facets=facets, target=0.0, n_facets=len(facets), rule=rule)


def flux_estimate(port, X, field, ng=8):
    """field(P) -> (len(P), 3, ncols) at points P; X: the node coordinates the data were sampled at (M's). Per column: sum over
    facets |Simpson(nodal samples) - Gauss_ng(field)|, the Gauss total, the Simpson total (all in the field's flux units)."""
    gx, gw = npl.leggauss(ng); est = None; tg = None; ts = None
    for F in port['facets']:
        d, s, (e1, e2) = F['d'], F['s'], F['e']; L1 = F['hi'][e1] - F['lo'][e1]; L2 = F['hi'][e2] - F['lo'][e2]; A = L1 * L2
        un = field(X[F['nodes'].ravel()])[:, d, :] * s                      # (9, ncols): u.n at the 9 nodes, [i, j] order
        simp = A * np.einsum('i,j,ijc->c', SIMPSON, SIMPSON, un.reshape(3, 3, -1))
        P = np.zeros((ng * ng, 3)); P[:, d] = F['lo'][d] if s < 0 else F['hi'][d]
        a, b = np.meshgrid(gx, gx, indexing='ij'); P[:, e1] = F['lo'][e1] + 0.5 * L1 * (a.ravel() + 1); P[:, e2] = F['lo'][e2] + 0.5 * L2 * (b.ravel() + 1)
        gauss = 0.25 * A * (np.outer(gw, gw).ravel()[:, None] * field(P)[:, d, :] * s).sum(0)
        est = np.abs(simp - gauss) if est is None else est + np.abs(simp - gauss)
        tg = gauss if tg is None else tg + gauss; ts = simp if ts is None else ts + simp
    return dict(estimate=est, gauss_total=tg, simpson_total=ts, ng=ng)


def deliver_rule(nulls, B, zd, port, rule='least_norm', target=0.0, normal=None, estimate=None, scale=1.0):
    """a port's data through each conservation functional in nulls: the port's own discrete flux phi = f_p . z_d[port] (f = B^T n)
    made equal to its target by the port's rule (RULES). 'least_norm' (the build): delta = -f_p (phi - target) / |f_p|^2;
    'uniform': delta = -normal (phi - target) / (f_p . normal); 'uncorrected' (the control): no change, the build's delta recorded
    as what it would have moved. estimate: the port's own error estimate of its flux (per column, the field's units; scale converts
    to B's). A mismatch |phi - target| above estimate + the sum's floor is a physical flux: InfeasibleData, whatever the rule.
    v05's contract.deliver, moved here unchanged in its arithmetic (hrd). Returns (z_d, records)."""
    from .contract import gam, unit, InfeasibleData
    if rule not in RULES:
        raise ValueError(rule)
    zd = np.array(zd, float); z2 = zd if zd.ndim == 2 else zd[:, None]; B = B.tocsr(); recs = []
    for d in nulls:
        if d['kind'] != 'conservation':
            continue
        f = np.asarray(B.T @ d['vec']).ravel(); fp = np.where(port, f, 0.0)
        if not np.any(fp):
            continue
        phi = fp @ z2; mis = phi - target
        fl = (gam(int(port.sum())) + 2 * unit(np.float64)) * (np.abs(fp) @ np.abs(z2))
        if rule in ('least_norm', 'uncorrected'):
            dl = np.outer(fp, mis) / (fp @ fp)
        else:
            nv = np.where(port, normal, 0.0); dl = np.outer(nv, mis) / (fp @ nv)
        rec = dict(name=d['name'], arm=rule, applied=rule != 'uncorrected', flux_before=[float(x) for x in phi], target=float(target),
                   floor=[float(x) for x in fl], mismatch_over_floor=[float(x) for x in np.abs(mis) / np.maximum(fl, np.finfo(float).tiny)],
                   move_max=[float(x) for x in np.abs(dl).max(0)], data_max=[float(x) for x in np.abs(z2[port]).max(0)],
                   move_rel=[float(x) for x in np.abs(dl).max(0) / np.maximum(np.abs(z2[port]).max(0), np.finfo(float).tiny)])
        if estimate is not None:
            est = scale * np.abs(np.asarray(estimate, float)); rec['estimate'] = [float(x) for x in est]
            rec['mismatch_over_estimate'] = [float(x) for x in np.abs(mis) / np.maximum(est + fl, np.finfo(float).tiny)]
            if max(rec['mismatch_over_estimate']) > 1:
                raise InfeasibleData('port flux %.3e exceeds its own quadrature error estimate %.3e: a physical flux into a sealed component'
                                     % (float(np.abs(mis).max()), float(est.max())), dict(deliver=rec))
        if rule != 'uncorrected':
            z2 = z2 - dl
        rec['flux_after'] = [float(x) for x in fp @ z2]; recs.append(rec)
    return (z2 if zd.ndim == 2 else z2[:, 0]), recs


def receive(ports, B, fr, spaces, zd):
    """hrd (wave 84): every port's data made compatible by its declared rule, before the contract's check (held_solve calls this on
    every step). ports: name -> a port dict (mask, rule, ...) or a bare mask (named only: no rule, no correction). Returns (z_d,
    record): per structural conservation functional the data's net flux on the data columns before and after (n^T B z_d, B's units),
    and per port its rule, whether it was judged against its own estimate, and the size of the correction (largest move, relative
    to the port's largest datum, per column)."""
    import time
    from .contract import declare_nulls
    t0 = time.time(); B = B.tocsr(); zd = np.array(zd, float); dc = ~np.asarray(fr, bool)
    cons = [d for d in declare_nulls(B, fr, spaces)['nulls'] if d['kind'] == 'conservation']

    def net(z):
        z2 = z if z.ndim == 2 else z[:, None]
        return [[float(x) for x in np.asarray(B.T @ d['vec']).ravel()[dc] @ z2[dc]] for d in cons]
    rec = dict(functionals=[d['name'] for d in cons], net_flux_in=net(zd), ports={})
    for name, P in (ports or {}).items():
        if not isinstance(P, dict):
            rec['ports'][name] = dict(rule=None, note='a named mask, not a port: reported by the check, no rule, no correction'); continue
        if P.get('rule') not in RULES:
            raise ValueError('port %s declares no compatibility rule (one of %r): %r' % (name, RULES, P.get('rule')))
        zd, dr = deliver_rule(cons, B, zd, np.asarray(P['mask'], bool), rule=P['rule'], target=P.get('target', 0.0), normal=P.get('normal'),
                              estimate=P.get('estimate'), scale=P.get('scale', 1.0))
        mv = [max(r['move_max'][j] for r in dr) for j in range(len(dr[0]['move_max']))] if dr else []
        mr = [max(r['move_rel'][j] for r in dr) for j in range(len(dr[0]['move_rel']))] if dr else []
        rec['ports'][name] = dict(rule=P['rule'], applied=P['rule'] != 'uncorrected', n_dofs=int(np.asarray(P['mask'], bool).sum()),
                                  judged=P.get('estimate') is not None, move_max=mv, move_rel=mr,
                                  move_rel_max=float(max(mr)) if mr else 0.0, deliveries=dr)
    rec['net_flux_out'] = net(zd); rec['t'] = round(time.time() - t0, 3)
    return zd, rec
