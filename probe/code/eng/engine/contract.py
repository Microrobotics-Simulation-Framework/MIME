"""contract (v05, wave 84): the feasibility contract for a law with a constraint role (d17's lead, bc90's four amendments).

A constrained step solves K u + B^T p = f, B u = g on the free unknowns, g = -B_d z_d. It has a solution only if n^T g = 0 for
every n in ker(B_f^T). The contract makes that kernel declared, checked and deflated, and makes no rank decision anywhere.

1. **Declared nulls, for the assembled system** (amendment 1). The law supplies its multiplier spaces (`spaces`): per space its
   rows, its region, the coefficients of the constant psi = 1 in it, and the row integrals of its basis (the constant's mass
   representation). The assembly decides which nulls apply, by structure only (amendment's "never by a run-time number"):
   - live rows: a row with a stored nonzero on a free column; the others are dead rows (trivial nulls e_r, declared by mask);
   - sealed components: connected components of the live rows through shared free columns (a topological integer), less any
     component an open port touches;
   - per sealed component one **conservation** functional: each region's primary (first) space's constant, summed;
   - per component and region, one **gauge** for each further space that holds the constant on that region (the constant
     stated twice: primary minus that space).
   Gauge or conservation is decided by this structure, never by a number. `verify` then checks |n^T B| under its computed floor:
   on every free column for both kinds, and on every data column too for a gauge (an identity of the row functions).
2. **Ports** (`deliver`): a port delivers its data through each conservation functional of its component; it makes its own
   discrete flux equal its own declared target (each port normalises its own share). The build's rule is the least-norm change
   on the port's dofs; `'uniform'` (one normal velocity on the port's facets) is the arm. Never a gauge. The change is reported
   with the port's own error estimate (amendment 4): a mismatch above the estimate is a physical flux and stops.
   hrd: the port declares its rule and held_solve applies it on every step (engine.ports.receive), recording the change's size.
5. **The rows by structure** (`row_check`, hrd): before any hold enters, two live constraint rows that are the same constraint on
   the free columns (one pattern, proportional within their assembly floor) stop as DependentRows, naming both.
3. **The check** (`check`): gamma = n^T B z_d per conservation functional and column against the computed rounding floor of that
   same sum; each dead row's data residual against its own floor. On failure a loud stop (`InfeasibleData`) naming the
   component, the functional, each port's contribution and the size. Never a silent correction.
4. **The deflated factor** (`Deflated`): Jacobi frame (S_ii scaled to 1), S_a = S + Y H Y^T with Y each null's residue
   direction (amendment 2: the mass representation for a conservation functional, so a residue below the floor lands as a
   uniform volume source; the Jacobi null direction for a gauge, whose residue is rounding by identity) and H chosen so the
   update is Q Q^T, Q orthonormal. Unpivoted Cholesky; then the **definiteness verdict** (amendment 3): the least eigenvalue of
   the computed factor's matrix against a computed floor (Cholesky's backward-error bound plus the Schur complement's measured
   error at its declared nulls). At or under the floor: `IndefiniteFactor`, naming the rows of the eigenvector. It never
   chooses rows. S_a is symmetric with N fixed, so one factor serves the adjoint.

Floors: gamma_m = m u / (1 - m u) (the classical bound for a sum of m terms), u the dtype's unit roundoff; an entry of B carries
the rounding of its assembly at its space's scale (the largest |entry| of the space), not at its own size. No tolerance in this
module is tuned; every line is a computed floor, and each verdict's margin is recorded."""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ASSEMBLY_TERMS = 1000     # declared by the Stokes law (dg.constraint_spaces): an upper bound on the floating-point terms summed
                          # into one entry of B (Gauss 5^3 a cell, at most 8 cells in a Q1 hat's support)


def unit(dtype):
    return float(np.finfo(dtype).eps) / 2


def gam(m, dtype=np.float64):
    """gamma_m = m u / (1 - m u)"""
    mu = np.asarray(m, float) * unit(dtype)
    return mu / (1 - mu)


class ContractStop(RuntimeError):
    """a loud stop of the contract; .record carries the numbers"""

    def __init__(self, msg, record):
        super().__init__(msg); self.record = record


class InfeasibleData(ContractStop):
    pass


class DeclarationError(ContractStop):
    pass


class IndefiniteFactor(ContractStop):
    pass


class DependentRows(ContractStop):
    """hrd: two live constraint rows that are the same constraint on the free columns, found by structure before any hold enters"""


def live_rows(B, fr):
    """live: a row with a stored nonzero on a free column (an exact test of the assembled entries, no tolerance)"""
    Bf = B[:, fr].tocsr(); return np.asarray(abs(Bf).sum(1)).ravel() > 0


def no_hold(reason):
    """lead84: the declared absence of a constraint hold. held_solve takes a hold or this, never a silent default: a step runs on
    the plain operator only where a reason says why (R alone has no M rows; the law-free toy; a control reproducing v05)."""
    return dict(tag='none', H=None, pin=None, reason=str(reason), info={})


def held_rows(H):
    """rows a hold touches: a stored nonzero in the row (an exact test of the assembled entries, no tolerance)"""
    return np.asarray(abs(H).sum(1)).ravel() > 0


def declare_nulls(B, fr, spaces, open_rows=None, drop=(), hold=None, force=()):
    """the assembled system's nulls, by structure. spaces: list of dict(name, region, rows, const, mass) (the law's). open_rows:
    rows an open (natural) port touches (their component is not sealed). drop: names of declarations left out (a control).
    lead84, hold: a constraint hold (dict(tag, H, pin); engine.selfhold.constraint_hold), entering the (2,2) block as -H. Its rows
    join the step (kept rows: the live rows and every row H touches), its couplings join components, and a candidate null is
    declared only when no hold acts on it, by structure: a hold acts on a vector when one of its pinning rows (hold['pin'], a row
    held to zero) lies in the vector's support. Rows held to their own neighbours' polynomial fit reproduce constants by
    construction, and every candidate is constant on each space of its component, so fit rows act on none (verify checks it on H).
    A lifted candidate is recorded in 'lifted' with its count of pinning rows. force: names declared even so (a control: a wrong
    declaration, which verify must stop). Returns dict(lv (kept rows), lv_B, dead, comp, ncomp, nulls, lifted, ...).
    lead85, the build: a hold never acts on a declared null. Every candidate stays declared; the hold is made orthogonal to the
    candidates a pinning row acts on (orth_hold: H' = H - h C^-1 h^T on the pinning rows' block), so they stay nulls of the held
    operator and the contract deflates them, as with no hold. decl['H'] is the hold the step uses (H', or H when nothing acts),
    decl['orth'] names the nulls it was made orthogonal to. Lifting (lead84's rule above) is the control: hold['orth'] False."""
    B = B.tocsr(); n = B.shape[0]; lvB = live_rows(B, fr); Bf = B[:, fr].tocsr()
    H = None if hold is None else hold.get('H')
    lv = (lvB | held_rows(H)) if H is not None else lvB
    Bl = Bf[lv]; P = abs(Bl).astype(bool).astype(np.int32); A = (P @ P.T).tocsr()   # int32: a count of shared free columns
    if H is not None:                                                                  # the hold's couplings (lead84)
        A = (A + abs(H.tocsr()[lv][:, lv]).astype(bool).astype(np.int32)).tocsr()
    ncomp, lab = connected_components(A, directed=False); comp = np.full(n, -1); comp[lv] = lab
    opened = set() if open_rows is None else set(int(c) for c in np.unique(comp[np.asarray(open_rows)]) if c >= 0)
    regions = []
    for s in spaces:
        if s['region'] not in regions:
            regions.append(s['region'])
    nulls = []
    for c in range(ncomp):
        inc = comp == c
        if c not in opened:
            v = np.zeros(n); ms = np.zeros(n)
            for r in regions:
                s0 = next(s for s in spaces if s['region'] == r); rw = s0['rows'][inc[s0['rows']]]
                v[rw] = s0['const'][inc[s0['rows']]]
                for s in spaces:   # the mass representation of the constant is every space's row integrals on the region
                    if s['region'] == r:
                        rw_ = s['rows'][inc[s['rows']]]; ms[rw_] = s['mass'][inc[s['rows']]]
            if np.any(v):
                nulls.append(dict(kind='conservation', name='cv[%d]' % c, comp=c, vec=v, mass=ms))
        for r in regions:
            ss = [s for s in spaces if s['region'] == r]
            for s in ss[1:]:
                v = np.zeros(n); s0 = ss[0]
                k0 = inc[s0['rows']]; k1 = inc[s['rows']]
                if k0.any() and k1.any():
                    v[s0['rows'][k0]] = s0['const'][k0]; v[s['rows'][k1]] = -s['const'][k1]
                    nulls.append(dict(kind='gauge', name='g[%d]:%s-%s' % (c, s0['name'], s['name']), comp=c, vec=v, mass=None))
    lifted = []; orth = []; Hu = H
    if H is not None and hold.get('orth', True):            # lead85: a hold never acts on a declared null (structure only)
        pin = np.asarray(hold['pin'], bool); act = []
        for d in nulls:
            npin = int((pin & (d['vec'] != 0)).sum())
            if npin:
                act.append(d); orth.append(dict(kind=d['kind'], name=d['name'], comp=d['comp'], n_pin_rows=npin, by=hold['tag']))
        if act:
            Hu, info = orth_hold(H, pin, [d['vec'] for d in act])
            for o, i_ in zip(orth, info):
                o.update(i_)
    elif H is not None:                                     # lead84 (the control, hold['orth'] False): a candidate a hold acts on is lifted
        pin = np.asarray(hold['pin'], bool); kept = []
        for d in nulls:
            npin = int((pin & (d['vec'] != 0)).sum()); forced = d['name'] in force or d['name'].split('[')[0] in force
            if npin and not forced:
                lifted.append(dict(kind=d['kind'], name=d['name'], comp=d['comp'], n_pin_rows=npin, by=hold['tag'], vec=d['vec']))
            else:
                kept.append(dict(d, forced=bool(npin and forced)))
        nulls = kept
    nulls = [d for d in nulls if d['name'].split('[')[0] not in drop and d['name'] not in drop]
    scale = np.zeros(n)                       # each row's assembly scale: the largest |entry| of its space (whole cells set it)
    hscale = np.zeros(n)                      # lead84: the hold's assembly scale, the largest |entry| of H in the row's space
    for s in spaces:
        scale[s['rows']] = float(abs(B[s['rows']]).max())
        if H is not None:
            Hs = abs(Hu.tocsr()[s['rows']]); hscale[s['rows']] = float(Hs.max()) if Hs.nnz else 0.0
    return dict(lv=lv, lv_B=lvB, dead=~lv, comp=comp, ncomp=int(ncomp), sealed=[c for c in range(ncomp) if c not in opened], nulls=nulls,
                lifted=lifted, orth=orth, H=Hu, n_live=int(lv.sum()), n_live_B=int(lvB.sum()), n_held_only=int((lv & ~lvB).sum()),
                n_dead=int((~lv).sum()), scale=scale, hscale=hscale, hold=None if hold is None else hold['tag'])


def orth_hold(H, pin, vecs):
    """lead85: the hold made orthogonal to the declared nulls it acts on. A pinning row (a row held to zero) acts on a null n through
    h = (H n) on the pinning rows (by structure: fit rows reproduce constants, so their action is rounding, and verify checks it on
    the result). The hold's rows are made orthogonal to the nulls along h: H' = P^T H P = H - h C^-1 h^T, P = I - N C^-1 h^T,
    C = N^T h. H' is the largest PSD part of H that does not act on N (the shorted operator), and eliminating the nulls' components
    from the system held by H gives exactly S0 + H': the velocity, and the multiplier up to the nulls, are those of the hold that
    lifts them. Only entries among the pinning rows change (the hold's own rows). Returns H' and, per null, |h| and C."""
    H = H.tocsr(); n = H.shape[0]; N = np.stack(vecs, 1); pr = np.nonzero(pin)[0]
    h = np.zeros((n, N.shape[1])); h[pr] = np.asarray(H[pr] @ N)            # the pinning rows' action, (n, k)
    C = N.T @ h; C = 0.5 * (C + C.T)
    hp = h[pr]; X = hp @ np.linalg.solve(C, hp.T); X = 0.5 * (X + X.T)       # the change, on the pinning rows' block only
    r_, c_ = np.meshgrid(pr, pr, indexing='ij')
    Hu = (H - sp.csr_matrix((X.ravel(), (r_.ravel(), c_.ravel())), shape=(n, n))).tocsr()
    info = [dict(h_max=float(np.abs(h[:, j]).max()), C=float(C[j, j]), n_changed=int(len(pr) ** 2)) for j in range(N.shape[1])]
    return Hu, info


def _col_terms(B):
    return np.diff(B.tocsc().indptr)


def _pattern(B):
    P = B.tocsr().copy(); P.data = np.ones_like(P.data); return P


def verify(decl, B, fr, terms=ASSEMBLY_TERMS, H=None):
    """|n^T B| under its floor gamma_{m_j} sum_r |n_r| s_r over the rows stored in column j, m_j = terms x nnz of column j, s_r the
    row's assembly scale (its space's largest |entry|: an entry is a sum of terms the size of a whole cell's, so its rounding is
    not bounded by its own size; a column of rounding-sized entries cancels nothing). On the free columns for every declared
    null, and on the data columns too for a gauge. lead84, H (the constraint hold, -H in the (2,2) block): every declared null
    must also satisfy |H n| under the same kind of floor (H's own assembly scale), and each lifted candidate's |H n| is recorded
    against that floor (the margin of the structural decision). Raises DeclarationError; returns the margins."""
    B = B.tocsr(); Pt = _pattern(B).T.tocsr(); m = terms * _col_terms(B); out = []
    if H is not None:
        H = H.tocsr(); Ph = _pattern(H); mh = terms * np.diff(H.indptr)
    for d in decl['nulls']:
        w = np.asarray(B.T @ d['vec']).ravel(); fl = gam(m) * np.asarray(Pt @ (np.abs(d['vec']) * decl['scale'])).ravel()
        cols = np.ones(len(w), bool) if d['kind'] == 'gauge' else fr
        r = np.abs(w[cols]) / np.maximum(fl[cols], np.finfo(float).tiny); k = int(np.argmax(r))
        rec = dict(name=d['name'], kind=d['kind'], worst_over_floor=float(r[k]), worst=float(np.abs(w[cols]).max()),
                   on='every column' if d['kind'] == 'gauge' else 'free columns')
        if d['kind'] == 'conservation':
            rec['data_weight_abs_sum'] = float(np.abs(w[~fr]).sum())
        out.append(rec)
        if r[k] > 1:
            raise DeclarationError('declared null %s is not a null of the assembled B: |n^T B| = %.3e on column %d, %.1f x its floor'
                                   % (d['name'], abs(w[cols][k]), int(np.nonzero(cols)[0][k]), r[k]), dict(verify=out))
        if H is not None:
            wh = H @ d['vec']; flh = gam(mh) * (Ph @ (np.abs(d['vec']) * decl['hscale']))
            rh = np.abs(wh) / np.maximum(flh, np.finfo(float).tiny); kh = int(np.argmax(rh))
            rec.update(H_worst_over_floor=float(rh[kh]), H_worst=float(np.abs(wh).max()), H_row=kh)
            if rh[kh] > 1:
                raise DeclarationError('declared null %s is not a null of the held operator: |H n| = %.3e on row %d, %.3g x its floor '
                                       '(the hold acts on it)' % (d['name'], abs(wh[kh]), kh, rh[kh]), dict(verify=out))
    if H is not None:
        for d in decl.get('lifted', []):
            wh = H @ d['vec']; flh = gam(mh) * (Ph @ (np.abs(d['vec']) * decl['hscale']))
            out.append(dict(name=d['name'], kind=d['kind'], lifted_by=d['by'], n_pin_rows=d['n_pin_rows'], H_lift_max=float(np.abs(wh).max()),
                            H_lift_over_floor=float((np.abs(wh) / np.maximum(flh, np.finfo(float).tiny)).max())))
    return out


def check(decl, B, fr, zd, ports=None, terms=ASSEMBLY_TERMS, dtype=np.float64, stop=True):
    """gamma = n^T B z_d per conservation functional and column, against the floor of that same sum; each dead row's data
    residual against its own floor; a gauge's data sum recorded (an identity). ports: dict name -> data-dof mask (full length),
    for each port's contribution. dtype: the arithmetic of the check (inputs rounded to it, sums in it). Raises InfeasibleData."""
    B = B.tocsr(); zd = np.asarray(zd); zd2 = zd if zd.ndim == 2 else zd[:, None]; dc = ~fr
    Bd = B[:, dc].tocsr(); Pdt = _pattern(Bd).T.tocsr(); Z = zd2[dc].astype(dtype); u_ = unit(dtype); m = terms * _col_terms(Bd); nd = int(dc.sum())
    recs = []; bad = []
    for d in decl['nulls']:
        w64 = np.asarray(Bd.T @ d['vec']).ravel(); w = w64.astype(dtype)
        g = (w[:, None] * Z).sum(0, dtype=dtype).astype(float)
        sw = (gam(m, dtype) * np.asarray(Pdt @ (np.abs(d['vec']) * decl['scale'])).ravel())[:, None] * np.abs(Z.astype(float))
        st = np.abs(w64)[:, None] * np.abs(Z.astype(float))
        fl = sw.sum(0) + (gam(nd, dtype) + 2 * u_) * st.sum(0)
        rec = dict(name=d['name'], kind=d['kind'], comp=d['comp'], gamma=[float(x) for x in g], floor=[float(x) for x in fl],
                   over_floor=[float(x) for x in np.abs(g) / np.maximum(fl, np.finfo(float).tiny)], dtype=np.dtype(dtype).name)
        if ports:
            rec['ports'] = {k: [float(x) for x in (w64[msk[dc]][:, None] * zd2[dc][msk[dc]]).sum(0)] for k, msk in ports.items()}
        recs.append(rec)
        if max(rec['over_floor']) > 1:
            bad.append(rec)
    Bdead = B[decl['dead']][:, dc]; rd = Bdead @ zd2[dc]
    fld = gam(m.max() if len(m) else 1) * decl['scale'][decl['dead']][:, None] * (_pattern(Bdead) @ np.abs(zd2[dc])) if Bdead.nnz else np.zeros_like(rd)
    dead = dict(n_dead=int(decl['dead'].sum()), max_res=float(np.abs(rd).max()) if rd.size else 0.0,
                over_floor=float((np.abs(rd) / np.maximum(fld, np.finfo(float).tiny)).max()) if rd.size else 0.0,
                n_touching_data=int((np.asarray(abs(Bdead).sum(1)).ravel() > 0).sum()) if rd.size else 0)
    out = dict(functionals=recs, dead_rows=dead)
    if stop:
        for rec in bad:
            if rec['kind'] == 'conservation':
                j = int(np.argmax(rec['over_floor']))
                pc = '; '.join('%s %.3e' % (k, v[j]) for k, v in rec.get('ports', {}).items())
                raise InfeasibleData('data incompatible with sealed component %d (%s), column %d: net flux %.3e against its rounding floor %.3e '
                                     '(%.3g x). Ports: %s. The region needs an open port or a storage law, or the port must deliver through the functional.'
                                     % (rec['comp'], rec['name'], j, rec['gamma'][j], rec['floor'][j], rec['over_floor'][j], pc or 'none named'), out)
            raise DeclarationError('gauge %s carries data weight %.3e, %.3g x its floor: not a gauge' % (rec['name'], max(map(abs, rec['gamma'])), max(rec['over_floor'])), out)
        if dead['over_floor'] > 1:
            raise InfeasibleData('a dead row (no free column) has data residual %.3e, %.3g x its floor' % (dead['max_res'], dead['over_floor']), out)
    return out


def deliver(decl, B, fr, zd, port, target=0.0, arm='least_norm', normal=None, estimate=None, scale=1.0):
    """a port's data through each conservation functional of its component: the port's own discrete flux phi = f_p . z_d[port]
    (f = B^T n) made equal to its target. arm 'least_norm' (the build): delta = -f_p (phi - target) / |f_p|^2; 'uniform': delta =
    -normal (phi - target) / (f_p . normal), normal the port's per-dof normal field. estimate: the port's own error estimate of
    its flux (per column, in the units of the field's flux; scale converts it to B's: B's flux = scale x the field's). A mismatch
    |phi - target| above estimate + the sum's floor is a physical flux: InfeasibleData. Returns (z_d corrected, record).
    hrd: the arithmetic lives in the port (engine.ports.deliver_rule), which held_solve now applies itself by the port's declared
    rule (ports.receive); this entry stays for callers that deliver by hand."""
    from .ports import deliver_rule
    if arm not in ('least_norm', 'uniform'):
        raise ValueError(arm)
    return deliver_rule(decl['nulls'], B, zd, port, rule=arm, target=target, normal=normal, estimate=estimate, scale=scale)


class Deflated:
    """the deflated Schur factor on the live rows. S: dense symmetric (live rows); decl: declare_nulls' output; lv: live mask.
    yarm: the residue's direction for a conservation functional, 'mass' (the build), 'euclid' (Y = n) or 'jacobi' (Y = D n): the
    arms of amendment 2. dtype: the factor's arithmetic. s_err: the Schur complement's measured asymmetry (Jacobi frame, Frobenius)
    if known. stop: raise on an indefinite verdict (False only in a control that measures)."""

    def __init__(self, S, decl, lv, yarm='mass', dtype=np.float64, s_err=0.0, stop=True):
        n = S.shape[0]; d = np.diag(S).copy()
        if np.any(d <= 0):
            k = int(np.argmin(d)); raise IndefiniteFactor('live row %d has Schur diagonal %.3e <= 0' % (k, d[k]), dict(row=k))
        self.sq = np.sqrt(d); self.dtype = dtype; self.n = n
        N = np.stack([nl['vec'][lv] for nl in decl['nulls']], 1) if decl['nulls'] else np.zeros((n, 0))
        Y = []
        for j, nl in enumerate(decl['nulls']):
            if nl['kind'] == 'conservation' and yarm == 'mass':
                Y.append(nl['mass'][lv])
            elif nl['kind'] == 'conservation' and yarm == 'euclid':
                Y.append(N[:, j])
            else:
                Y.append(d * N[:, j])                                     # the Jacobi null direction: Y^ = D^1/2 n
        Y = np.stack(Y, 1) if Y else np.zeros((n, 0))
        Sh = S / self.sq[:, None]; Sh /= self.sq[None, :]                # = S / sq / sq in one array (lead84: memory; the same bits)
        Nh = N * self.sq[:, None]; Yh = Y / self.sq[:, None]
        k = N.shape[1]; rec = dict(n=n, k=k, yarm=yarm, dtype=np.dtype(dtype).name, names=[nl['name'] for nl in decl['nulls']],
                                   tr_factored=float(d.sum()))   # lead84: the trace of the S it factors (which operator it sees)
        if k:
            No, _ = np.linalg.qr(Nh); Qy, _ = np.linalg.qr(Yh)
            rec['cos_Y_N'] = [float(x) for x in np.linalg.svd(Qy.T @ No, compute_uv=False)]
            rho_N = float(np.linalg.norm(Sh @ No))                        # the computed S's error at its exact declared nulls
            Sa = Qy @ Qy.T; Sa += Sh                                        # = Sh + Qy Qy^T (addition commutes; one array fewer)
        else:
            rec['cos_Y_N'] = []; rho_N = 0.0; Sa = Sh
        del Sh
        T_ = np.add(Sa, Sa.T); T_ *= 0.5; Sa = T_; del T_                   # = 0.5 (Sa + Sa^T)
        A = Sa.astype(dtype) if np.dtype(dtype) != np.float64 else Sa       # float64: the same values, no copy
        try:
            R = sla.cholesky(A, lower=False, check_finite=True)
            ok_chol = True
        except np.linalg.LinAlgError as ex:
            ok_chol = False; R = None; rec['cholesky_error'] = str(ex)
        uf = unit(dtype); tr = float(np.trace(Sa))
        rho_chol = float(gam(n + 1, dtype) * tr)                         # |dA|_2 <= gamma_{n+1} | |R^T| |R| |_2 <= gamma_{n+1} trace
        rho_rep = float(np.linalg.norm(A.astype(float) - Sa)) if dtype != np.float64 else 0.0   # the input's rounding to dtype
        rec.update(rho_N=rho_N, rho_sym=float(s_err), rho_chol_apriori=rho_chol, rho_rep=rho_rep, u=uf)
        if ok_chol:
            Rd = R.astype(float)
            if dtype != np.float64:                                         # the factor's measured backward error (float64 product)
                rec['rho_chol_measured'] = float(np.linalg.norm(Rd.T @ Rd - A.astype(float)))
            lam, vec, it = self._lam_min(Rd)
            rec.update(lam_min=lam, lam_iter=it)
            floor = rho_N + float(s_err) + rho_rep + (rec['rho_chol_measured'] if dtype != np.float64 else rho_chol)
            floor_ap = rho_N + float(s_err) + rho_rep + rho_chol
            rec.update(floor=floor, floor_apriori=floor_ap, lam_over_floor=lam / floor, lam_over_floor_apriori=lam / floor_ap,
                       min_pivot=float((np.diag(Rd) ** 2).min()))
            definite = lam > floor
        else:
            w, V = sla.eigh(Sa, subset_by_index=[0, 0]); lam = float(w[0]); vec = V[:, 0]; definite = False
            rec.update(lam_min=lam, floor=rho_N + float(s_err) + rho_chol)
        rec['definite'] = bool(definite)
        if not definite:
            a = np.abs(vec); o = np.argsort(-a); cs = np.cumsum(a[o] ** 2) / (a ** 2).sum(); nk = int(np.searchsorted(cs, 0.99) + 1)
            rec['rows'] = [int(i) for i in o[:min(nk, 24)]]; rec['rows_share'] = [float(a[i] ** 2 / (a ** 2).sum()) for i in o[:min(nk, 24)]]
            rec['n_rows_99'] = nk; self.rec = rec
            if stop:
                raise IndefiniteFactor('the deflated Schur factor is not definite at its floor: least eigenvalue %.3e, floor %.3e; an undeclared null '
                                       'on %d live rows (largest: %s)' % (lam, rec['floor'], nk, rec['rows'][:8]), rec)
        self.R = R; self.rec = rec

    @staticmethod
    def _lam_min(R):
        """the least eigenvalue of R^T R by Lanczos on its inverse (ARPACK, a fixed start, tol 0); its eigenvector"""
        from scipy.sparse.linalg import LinearOperator, eigsh
        n = R.shape[0]; cnt = [0]

        def inv(x):
            cnt[0] += 1; y = sla.solve_triangular(R, np.asarray(x, float).ravel(), trans='T', check_finite=False)
            return sla.solve_triangular(R, y, check_finite=False)
        if n <= 2:
            w, V = np.linalg.eigh(R.T @ R); return float(w[0]), V[:, 0], 0
        v0 = np.random.default_rng(5).standard_normal(n)
        mu, V = eigsh(LinearOperator((n, n), matvec=inv, dtype=float), k=1, which='LA', v0=v0, tol=0.0)
        return float(1.0 / mu[0]), V[:, 0], cnt[0]

    def solve(self, r):
        """p = S_a^-1 r (r: live rows, one or more columns). With no factor (stop off and the Cholesky itself failed) it stops: a
        measuring control may read the verdict, never solve through a factor that does not exist."""
        if self.R is None:
            raise IndefiniteFactor('no factor to solve with: the Cholesky of the deflated Schur matrix failed (%s)' % self.rec.get('cholesky_error'), self.rec)
        r = np.asarray(r, float); rh = (r.T / self.sq).T.astype(self.dtype)
        y = sla.cho_solve((self.R, False), rh, check_finite=False).astype(float)
        return (y.T / self.sq).T


def schur_asym(S_raw):
    """the measured error of a computed Schur complement: the Frobenius norm of its antisymmetric part in the Jacobi frame"""
    d = np.sqrt(np.abs(np.diag(S_raw))); d[d == 0] = 1.0
    T_ = np.subtract(S_raw, S_raw.T); T_ *= 0.5; T_ /= d[:, None]; T_ /= d[None, :]   # = 0.5 (S - S^T) / d / d (lead84: in place)
    return float(np.linalg.norm(T_))


def row_check(B, fr, spaces, terms=ASSEMBLY_TERMS, stop=True):
    """hrd (wave 84): duplicates among the live constraint rows, judged on the rows' structure before any hold enters. Why: g1rs
    found that a duplicated constraint on a low-theta held row passes the deflated factor as definite under the hold (the copy's
    hold diagonal regularises it; the hold is orthogonal to the declared nulls, not to an undeclared one), while with no hold the
    factor stops and names both copies. So the check reads B, never S + H.
    Rows are grouped by their pattern on the free columns (an exact, integer test, as fast.py's dup_rows). Within a group a pair
    (r, o) is the same constraint when o - c r = 0 within the pair's assembly floor, c = o_k / r_k at the reference row's largest
    entry k; the reference r is the row whose largest entry stands higher over its own space's scale. An entry of B carries
    gamma_terms x its space's scale s (the space's largest |entry|, as verify's floors), a scale that does not fall with theta, so
    the floor is 2 gamma (s_o + |c| s_r) + 2u (max|o| + |c| max|r|) (c's own rounding included: |c r_i| <= |o_k| |r_i| / |r_k|). A
    distinct low-theta row leaves a residual of its own size, theta s, against 2 gamma s. (hrd's first floor normalised o by its
    entry at r's pivot, which in R's DG rows is itself at rounding: 44-46 clean pairs stopped on the small rung; fixed.)
    The pattern and the comparison use each row's resolved entries (|entry| > 2 gamma s; a rounding-sized entry is noise, within
    the floor, and its being exactly zero or not moves with the machine). A live row with no resolved entry is at rounding: it
    has no structure to judge, so it is not paired; it is listed in rows_at_rounding (hrd's probe: f15 near's M_q1 row 919,
    theta 4.8e-9, its largest entry 2.1e-15 of its space's scale, paired with an M_p0 row and stopped the clean build).
    int2 (lead88, F0's decision on hrd's question, 11 Dec): such a row is REPORTED: every one is listed in every solve's record with
    its size (max_abs, its space's scale, max_over_scale), neither dropped nor stopped on; the step's definiteness verdict stays the
    loud stop. Registry: engine.declared.REGISTRY 'rows_at_rounding', 'row_check_pairs'.
    O(nnz) to group; pairs only within a group. It does not see a dependence among three or more rows (no rank is
    decided here; the unheld factor's definiteness verdict is the general detector, and a hold masks that on its rows).
    Raises DependentRows naming both rows; returns the record: groups that share a pattern, pairs judged, the least margin of a
    clean pair (over_floor; > 1 is distinct), rows whose largest entry is at their assembly rounding, rows in no space, time."""
    import time
    t0 = time.time(); B = B.tocsr(); n = B.shape[0]; lv = live_rows(B, fr); Bf = B[:, fr].tocsr(); Bf.sort_indices()
    scale = np.zeros(n); where = np.full(n, -1)
    for k_, s_ in enumerate(spaces):
        rw = np.asarray(s_['rows']); scale[rw] = float(abs(B[rw]).max()); where[rw] = k_
    g = float(gam(terms)); u_ = float(unit(np.float64)); groups = {}; at_round = []; n_nospace = 0
    for i in np.nonzero(lv)[0]:
        a0, a1 = Bf.indptr[i], Bf.indptr[i + 1]; v = Bf.data[a0:a1]; idx = Bf.indices[a0:a1]; s_i = scale[i]
        if where[i] < 0:
            n_nospace += 1; s_i = float(np.abs(v).max())
        rs = np.abs(v) > 2 * g * s_i                                          # the row's resolved entries: above its assembly floor
        if not rs.any():                                                      # a live row at rounding: no structure to judge; listed
            at_round.append(dict(row=int(i), space=spaces[where[i]]['name'] if where[i] >= 0 else None, max_abs=float(np.abs(v).max()), scale=float(s_i), max_over_scale=float(np.abs(v).max() / s_i)))
            continue
        idx = idx[rs]; v = v[rs]; k = int(np.argmax(np.abs(v)))
        groups.setdefault(idx.tobytes(), []).append((int(i), v, k, s_i))
    pairs = 0; shared = 0; hits = []; least = None
    for rows in groups.values():
        if len(rows) < 2:
            continue
        shared += 1
        for x in range(len(rows)):
            for y in range(x + 1, len(rows)):
                (i, a, ka, sa), (j, b, kb, sb) = rows[x], rows[y]
                (rr, kr, sr), (oo, so) = ((a, ka, sa), (b, sb)) if abs(a[ka]) / sa >= abs(b[kb]) / sb else ((b, kb, sb), (a, sa))
                c = oo[kr] / rr[kr]; d = float(np.abs(oo - c * rr).max())
                fl = float(2 * g * (so + abs(c) * sr) + 2 * u_ * (np.abs(oo).max() + abs(c) * np.abs(rr).max())); r = d / fl; pairs += 1
                one = dict(rows=[i, j], spaces=[spaces[where[i]]['name'] if where[i] >= 0 else None, spaces[where[j]]['name'] if where[j] >= 0 else None],
                           residual=d, floor=fl, over_floor=r, ratio=float(c))
                if r <= 1:
                    hits.append(one)
                elif least is None or r < least['over_floor']:
                    least = one
    out = dict(n_live=int(lv.sum()), n_groups_shared=shared, n_pairs=pairs, n_dependent=len(hits), dependent=hits[:8], least_clean=least,
               n_rows_at_rounding=len(at_round), rows_at_rounding=at_round, n_rows_no_space=n_nospace, terms=int(terms), t=round(time.time() - t0, 3))
    if stop and hits:
        h = hits[0]
        raise DependentRows('constraint rows %d (%s) and %d (%s) are the same constraint on the free columns: proportional (ratio %.6g) '
                            'within %.3g x their assembly floor; %d such pair(s). A hold would regularise this, not report it.'
                            % (h['rows'][0], h['spaces'][0], h['rows'][1], h['spaces'][1], h['ratio'], h['over_floor'], len(hits)), dict(rows_check=out))
    return out


_RANK_LAST = {}


def row_rank(B, fr, decl, stop=True):
    """int4 (lead90, F0's brief W84_INT4 item 6; registry 'rows_rank'): the rank of the live constraint rows on the free columns,
    the dependence row_check cannot see (three or more rows). The rows are scaled to unit norm (R = D^-1 B_l); their Gram R R^T plus
    the projector on the structure's null vectors (decl's nulls and lifted candidates, each y scaled to D y, an orthonormal basis by
    SVD) is PSD and has full rank exactly when every dependence among the rows is one the declaration accounts for. One pivoted
    Cholesky (LAPACK dpstrf, its default tolerance n u max diag): rank < n_live is a dependence; its vector (from the factor's
    trailing column) names the rows in it. Cost O(n_live^3) dense, recorded (t); the last result is kept by a hash of the rows and
    the vectors, so the steps of one build pay once. Raises DependentRows naming the rows; returns the record."""
    import time, hashlib
    from scipy.linalg import lapack, solve_triangular
    t0 = time.time(); B = B.tocsr(); lvB = live_rows(B, fr); Bl = B[:, fr].tocsr()[lvB].tocsr(); n = Bl.shape[0]
    vecs = [d['vec'][lvB] for d in list(decl['nulls']) + list(decl.get('lifted', []))]
    Y = np.stack(vecs, 1) if vecs else np.zeros((n, 0))
    key = hashlib.sha256(b''.join([Bl.data.tobytes(), Bl.indices.tobytes(), Bl.indptr.tobytes(), np.ascontiguousarray(Y).tobytes()])).hexdigest()
    if key in _RANK_LAST:
        rec = dict(_RANK_LAST[key], cached=True, t=round(time.time() - t0, 3))
    else:
        rn = np.sqrt(np.asarray(Bl.multiply(Bl).sum(1)).ravel()); R = (sp.diags(1.0 / rn) @ Bl).tocsr()
        Gm = (R @ R.T).toarray(); k = 0
        if Y.shape[1]:
            U, sv, _ = np.linalg.svd(Y * rn[:, None], full_matrices=False); keep = sv > sv.max() * n * unit(np.float64); k = int(keep.sum())
            Gm += U[:, keep] @ U[:, keep].T
        dg = float(Gm.diagonal().max()); c, piv, rank, info = lapack.dpstrf(Gm, tol=-1.0, lower=0); del Gm
        rank = int(rank); tol = n * float(unit(np.float64)) * dg; piv = piv - 1
        rec = dict(n_live=int(n), k_filled=k, rank=rank, tol=tol, least_pivot=float(c[rank - 1, rank - 1] ** 2) if rank else None,
                   n_dependent=int(n - rank), dependent=[], cached=False)
        rec['least_over_tol'] = None if rec['least_pivot'] is None else rec['least_pivot'] / tol
        if rank < n:
            x = solve_triangular(np.triu(c[:rank, :rank]), c[:rank, rank]); v = np.zeros(n); v[piv[:rank]] = -x; v[piv[rank]] = 1.0
            rows = np.nonzero(lvB)[0]; big = np.argsort(-np.abs(v))[:8]; big = big[np.abs(v[big]) > 1e-6 * np.abs(v).max()]
            rec['dependent'] = [dict(row=int(rows[i]), coef=float(v[i])) for i in big]
        del c
        rec['t'] = round(time.time() - t0, 3); _RANK_LAST.clear(); _RANK_LAST[key] = {k_: v_ for k_, v_ in rec.items() if k_ != 't'}
    if stop and rec['rank'] < rec['n_live']:
        raise DependentRows('the live constraint rows have rank %d of %d with the declared nulls filled: a dependence no declaration accounts '
                            'for, among rows %s (pivoted Cholesky of the rows\' Gram, tol %.3g)' % (rec['rank'], rec['n_live'],
                            [d['row'] for d in rec['dependent']], rec['tol']), dict(rows_rank=rec))
    return rec


def held_solve(Kst, B, fr, zd, f_extra, spaces, nref=2, S=None, s_err=None, ports=None, yarm='mass', dtype=np.float64,
               drop=(), stop=True, keep=False, hold=None, force=(), S_plain=None, S_tag=None, route=None, diag_arm='auto'):
    """the constrained step under the contract: (K) z + B^T p = f on the free rows, B z - H p = g on the kept rows, data z_d.
    f_extra: the load on all rows (e.g. the hold's C3^T W t), (n_dofs x cols). Declares, verifies, checks, factors (deflated) and
    solves with nref steps of refinement on the whole held saddle. Returns dict(z, p, lv, rec[, S, S_tag, defl]).
    lead84: hold is required, a constraint hold (engine.selfhold.constraint_hold: H = sigma_p H_p, the (2,2) block's -H) or
    no_hold(reason); the step never runs on the plain operator by default. Kst is the caller's velocity operator (the read-out
    passes K + sigma H_u). Every solve, the factor and its verdict see S = B_l Kst^-1 B_l^T + H_l on the kept rows; rec['operator']
    records what each saw (traces, the hold's share; the solution's residual against the held and the unheld constraint).
    S: a held Schur complement from an earlier call with the same hold (S_tag must equal hold['tag']). S_plain: [S0, lv0, s_err],
    the plain B_l Kst^-1 B_l^T on the live rows lv0 from an earlier unheld call with the same Kst (popped from the list, so the
    caller keeps no second reference); it is embedded in the kept rows and H_l added.
    lead85: H is the hold as declare_nulls returns it (orthogonal to every declared null, decl['H']); rec['orth'] names the nulls.
    hrd: before the hold enters, row_check judges the live constraint rows by structure (a duplicate stops, DependentRows; the
    record is rec['rows_check']); before the check, every port in ports (a dict with a declared 'rule', engine.ports) has its data
    made compatible by that rule (ports.receive), and rec['port_data'] records each correction's size. A bare mask in ports is
    named for the check's report only.
    fro: route 'sparse' (the build): no dense S. The Jacobi frame d = diag(S) is read block by block from K's factor (diag_arm
    'fwd', the default 'auto' when K's factor has no perturbed pivot: PARDISO's forward and diagonal phases, half the flops, each
    entry within 1.2e-14 of the dense S's measured; 'solve': bit-identical to it, the default when K's factor perturbed a pivot),
    and the deflated factor and its certificate are engine.sparse_cert.SparseDeflated (one bordered sparse LDL^T at the floor's
    a-priori part: its count the certificate, shift-invert Lanczos for lambda_min, every later solve through it). S and S_plain
    then carry diagonals: S = dict(route='sparse', d, d0) from an earlier sparse call (S_tag as before), S_plain = [d0, lv0(, any)]
    with d0 = diag(B_l Kst^-1 B_l^T) on lv0. route 'dense' is lead85's path, the control (contract._schur, Deflated). A float32
    step takes the dense route and says so (rec['route_reason']). route None (the default) chooses by what the caller hands in or
    asks back: 'dense' when it passes a dense S or S_plain, asks keep=True (a kept S is read densely by the drivers that keep it), or
    steps in float32; 'sparse' otherwise. rec['route'] and rec['route_reason'] record the choice."""
    import time
    from .hold import sym
    from .core import m
    if hold is None:
        raise TypeError('held_solve needs hold=: a constraint hold (engine.selfhold.constraint_hold) or contract.no_hold(reason)')
    from .ports import receive
    t0 = time.time(); B = B.tocsr(); zd = np.asarray(zd, float); H = hold.get('H')
    rows_rec = row_check(B, fr, spaces, stop=stop)                           # hrd: the constraint rows by structure, before the hold enters
    decl = declare_nulls(B, fr, spaces, drop=drop, hold=hold, force=force); lv = decl['lv']; Bl = B[:, fr].tocsr()[lv].tocsr()
    rank_rec = row_rank(B, fr, decl, stop=stop)                            # int4: the rows' rank, any dependence the declaration does not hold
    H = decl['H']                                                            # lead85: the hold the step uses (H', orthogonal to the nulls)
    Hl = None if H is None else H.tocsr()[lv][:, lv].tocsr()
    rec = dict(n_u=int(fr.sum()), n_p=int(B.shape[0]), n_live=decl['n_live'], n_live_B=decl['n_live_B'], n_held_only=decl['n_held_only'],
               n_dead=decl['n_dead'], n_comp=decl['ncomp'], sealed=decl['sealed'], nulls=[(d['kind'], d['name']) for d in decl['nulls']],
               lifted=[(d['kind'], d['name'], d['n_pin_rows'], d['by']) for d in decl['lifted']], forced=[d['name'] for d in decl['nulls'] if d.get('forced')],
               orth=decl['orth'])
    rec['rows_check'] = rows_rec
    rec['rows_rank'] = rank_rec
    rec['verify'] = verify(decl, B, fr, H=H)
    zd, rec['port_data'] = receive(ports, B, fr, spaces, zd)                 # hrd: each port's data made compatible by its declared rule
    pm = None if ports is None else {k: (v['mask'] if isinstance(v, dict) else v) for k, v in ports.items()}
    rec['check'] = check(decl, B, fr, zd, ports=pm, stop=stop)
    Kf = sym(Kst, fr); ps, Ku, fi = m.factor_pardiso(Kf, True)
    if route is None:
        dense_in = isinstance(S, np.ndarray) or (S_plain is not None and np.ndim(S_plain[0]) == 2)
        route = 'dense' if (dense_in or keep or np.dtype(dtype) != np.float64) else 'sparse'
        rec['route_reason'] = 'auto: ' + ('a dense S or S_plain given' if dense_in else 'keep=True (a kept S is read densely)' if keep
                                          else 'float32 step' if np.dtype(dtype) != np.float64 else 'the build')
    if route == 'sparse' and np.dtype(dtype) != np.float64:
        route = 'dense'; rec['route_reason'] = 'float32 step: the sparse certificate is float64 only (the dense float32 factor is the arm)'
    rec['route'] = route
    if route == 'sparse':
        from . import sparse_cert as sc
        sv = None                                                            # K's solves with its indices made once (fro)
        if S is not None:
            if S_tag != hold['tag']:
                raise ValueError('a held Schur diagonal for hold %r passed to a step with hold %r' % (S_tag, hold['tag']))
            if not (isinstance(S, dict) and S.get('route') == 'sparse'):
                raise ValueError('the sparse route takes S from an earlier sparse step (dict route=sparse), not a dense S')
            d0 = S['d0']; d = S['d'].copy(); tr0 = None; trH = None
        else:
            if S_plain is not None:
                d0B, lv0 = S_plain.pop(0), S_plain.pop(0); del S_plain[:]
                if not np.array_equal(lv0, decl['lv_B']):
                    raise RuntimeError('S_plain: its live rows differ from this step\'s')
                d0 = np.zeros(int(lv.sum())); d0[np.nonzero(lv0[lv])[0]] = d0B
            else:
                arm = diag_arm if diag_arm != 'auto' else ('fwd' if fi['perturbed'] == 0 else 'solve'); rec['diag_arm'] = arm
                sv = sc.Solver(ps, Ku) if arm == 'fwd' else None; d0 = sc.schur_diag(ps, Ku, Bl, arm=arm, sv=sv)
            d = d0.copy(); tr0 = float(d0.sum()); trH = 0.0
            if Hl is not None:
                Hc = Hl.tocoo(); dm = Hc.row == Hc.col; np.add.at(d, Hc.row[dm], Hc.data[dm]); trH = float(Hl.diagonal().sum())
        S = dict(route='sparse', d=d, d0=d0); s_err = None
    elif S is not None:
        if S_tag != hold['tag']:
            raise ValueError('a held Schur complement for hold %r passed to a step with hold %r' % (S_tag, hold['tag']))
        tr0 = None; trH = None
    else:
        if S_plain is not None:
            S0, lv0, s_err = S_plain.pop(0), S_plain.pop(0), S_plain.pop(0)
            if not np.array_equal(lv0, decl['lv_B']):
                raise RuntimeError('S_plain: its live rows differ from this step\'s')
            if int(lv.sum()) == int(lv0.sum()):
                S = S0
            else:
                S = np.zeros((int(lv.sum()),) * 2); pos = np.nonzero(lv0[lv])[0]
                for i0 in range(0, len(pos), 2048):
                    S[pos[i0:i0 + 2048][:, None], pos[None, :]] = S0[i0:i0 + 2048]
            del S0
        else:
            S, s_err = _schur(ps, Ku, Bl)
        tr0 = float(np.trace(S)); trH = 0.0
        if Hl is not None:
            Hc = Hl.tocoo(); np.add.at(S, (Hc.row, Hc.col), Hc.data); trH = float(Hl.diagonal().sum())
    rec['operator'] = dict(constraint_hold=hold['tag'], hold_reason=hold.get('reason'), hold_info=hold.get('info', {}), H_nnz=0 if Hl is None else int(Hl.nnz),
                           tr_S_plain=tr0, tr_H=trH, H_share=None if tr0 is None else trH / (tr0 + trH), S_reused=tr0 is None)
    t_s = time.time() - t0
    t1 = time.time()
    if route == 'sparse':
        D = sc.SparseDeflated(dict(Kf=Kf, ps=ps, Ku=Ku, Bl=Bl, Hl=Hl, free_K=True, sv=sv), S['d'], decl, lv, yarm=yarm, dtype=dtype,
                              stop=stop)
    else:
        D = Deflated(S, decl, lv, yarm=yarm, dtype=dtype, s_err=s_err or 0.0, stop=stop)
    t_d = time.time() - t1
    rec['factor'] = D.rec
    if tr0 is not None:
        rec['operator']['tr_factored_minus_S_plain_minus_H_rel'] = abs(D.rec['tr_factored'] - tr0 - trH) / abs(D.rec['tr_factored'])
    ff = (f_extra - Kst @ zd)[fr]; gl = -(B @ zd)[lv]

    def con(uf, pl):
        return Bl @ uf - (Hl @ pl if Hl is not None else 0.0)

    def one(rf, rc):
        if route == 'sparse':                                                # fro: one solve with the bordered factor (K's is freed)
            return D.solve_saddle(rf, rc)
        y = ps.solve(Ku, rf); pl = D.solve(Bl @ y - rc)
        return ps.solve(Ku, rf - Bl.T @ pl), pl
    uf, pl = one(ff, gl); hist = []
    for it in range(nref + 1):
        rf = ff - Kf @ uf - Bl.T @ pl; rc = gl - con(uf, pl)
        hsc = (abs(Bl) @ np.abs(uf)) + (abs(Hl) @ np.abs(pl) if Hl is not None else 0.0)
        hist.append(dict(r_mom=float(np.abs(rf).max() / max(np.abs(ff).max(), 1e-300)), r_con=float(np.abs(rc).max() / max(hsc.max(), 1e-300))))
        if it == nref:
            break
        du, dp = one(rf, rc); uf = uf + du; pl = pl + dp
    if route != 'sparse':
        ps.free_memory(everything=True)
    z = zd.copy(); z[fr] = uf; p = np.zeros((B.shape[0],) + zd.shape[1:]); p[lv] = pl
    Bz = (B @ z)[lv]; Hp_ = Hl @ pl if Hl is not None else np.zeros_like(Bz)
    rec.update(kneg=fi['nneg'], kpert=fi['perturbed'], refine=hist, con_res_max=float(np.abs(Bz - Hp_).max()),
               con_res_unheld_max=float(np.abs(Bz).max()), Hp_max=float(np.abs(Hp_).max()),
               D_p=[float(x) for x in np.atleast_1d(np.einsum('i...,i...->...', pl, Hp_))],
               t_schur=round(t_s, 1), t_deflate=round(t_d, 2), t_solve=round(time.time() - t0, 1))
    out = dict(z=z, p=p, lv=lv, B=B, fr=fr, rec=rec, decl=decl, Hl=Hl)
    if keep:
        out.update(S=S, S_tag=hold['tag'], defl=D, s_err=s_err)
    elif route == 'sparse':
        D.free()
    return out


def _schur(ps, Ku, Bl):
    """S = Bl K^-1 Bl^T (dense) from an existing factor, and its measured asymmetry; returns the symmetrised S (lead84: the same
    operations in place, one n x n array fewer)"""
    S = np.zeros((Bl.shape[0],) * 2); BT = Bl.T.tocsc()
    for i0 in range(0, Bl.shape[0], 256):
        i1 = min(i0 + 256, Bl.shape[0]); S[:, i0:i1] = Bl @ ps.solve(Ku, np.asarray(BT[:, i0:i1].todense()))
    a = schur_asym(S)
    T_ = np.add(S, S.T); del S; T_ *= 0.5
    return T_, a
