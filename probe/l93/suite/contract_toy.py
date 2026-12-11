"""v05: the contract on synthetic constraint laws (no geometry; seconds). Law-free checks of engine.contract:
- T1 one sealed component, a region holding the constant in two spaces: one conservation functional and one gauge, by structure;
  the deflated solve on delivered data equals the reduced saddle (one row of each null family removed) at rounding.
- T2 two sealed components: two conservation functionals, each checked and delivered on its own ports.
- T3 an open port on one component: that component declares no conservation functional (its constant is not a null).
- T4 a conservation functional whose ports all carry zero data stays a conservation functional (structure, not a number).
Plants that must stop: incompatible data (check), a deleted declaration and a duplicate row (factor; float64 and float32).
usage: python -I -B suite/contract_toy.py <out.jsonl>; exit 0 only if every test passes and every plant stops."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np   # noqa: E402
import scipy.sparse as sp   # noqa: E402
from engine import rt, contract as ct   # noqa: E402
from engine.rt import put   # noqa: E402

RES = []


def say(name, v, **rec):
    RES.append(v); put(stage='test', name=name, verdict=v, **rec, ok=True); print(f'TEST {name} toy {v}', flush=True)


def law(rng, nu, nd, ma, mb):
    """rows of two spaces on one region: 1^T CA = 0 on the free columns (conservation), 1^T CB = 1^T CA on every column (gauge)"""
    n = nu + nd; CA = rng.standard_normal((ma, n)) * (rng.random((ma, n)) < 0.4); CA[-1] -= CA.sum(0) * np.r_[np.ones(nu), np.zeros(nd)]
    CB = rng.standard_normal((mb, n)) * (rng.random((mb, n)) < 0.4); CB[-1] += CA.sum(0) - CB.sum(0)
    return CA, CB


def main():
    out = sys.argv[1]; rt.start(dict(tag='contract-toy'), out, echo=False); t0 = time.time(); rng = np.random.default_rng(90)
    # T1
    nu, nd, ma, mb = 60, 12, 10, 8; CA, CB = law(rng, nu, nd, ma, mb); n = nu + nd
    B = sp.csr_matrix(np.vstack([CA, CB, np.zeros((1, n))])); fr = np.r_[np.ones(nu, bool), np.zeros(nd, bool)]
    spaces = [dict(name='A', region='M', rows=np.arange(ma), const=np.ones(ma), mass=np.ones(ma)),
              dict(name='B', region='M', rows=np.arange(ma, ma + mb), const=np.ones(mb), mass=np.ones(mb))]
    d = ct.declare_nulls(B, fr, spaces); kinds = [x['kind'] for x in d['nulls']]
    say('T1_declared', 'PASS' if kinds == ['conservation', 'gauge'] and d['n_dead'] == 1 else 'FAIL', kinds=kinds, n_dead=d['n_dead'])
    vf = ct.verify(d, B, fr); say('T1_verified', 'PASS' if max(v['worst_over_floor'] for v in vf) <= 1 else 'FAIL', verify=vf)
    K = rng.standard_normal((nu, nu)); K = K @ K.T + nu * np.eye(nu); Kc = rng.standard_normal((nu, nd))
    Kst = sp.csr_matrix(np.block([[K, Kc], [Kc.T, np.eye(nd) * 100]]))
    zd = np.zeros((n, 2)); zd[nu:] = rng.standard_normal((nd, 2))
    try:
        ct.check(d, B, fr, zd); say('T1_incompatible@plant_stops', 'MISSED')
    except ct.InfeasibleData as ex:
        say('T1_incompatible@plant_stops', 'DETECTED', msg=str(ex)[:300])
    zc, drec = ct.deliver(d, B, fr, zd, ~fr); sol = ct.held_solve(Kst, B, fr, zc, np.zeros_like(zc), spaces, keep=True, hold=ct.no_hold('law-free toy: no hold'))
    keep = [i for i in range(ma + mb) if i not in (0, ma)]; Bk = B[:, fr].toarray()[keep]; ff = -(Kst @ zc)[fr]; g = -(B @ zc)[keep]
    Ms = np.block([[K, Bk.T], [Bk, np.zeros((len(keep),) * 2)]]); x = np.linalg.solve(Ms, np.r_[ff, g]); kap = float(np.linalg.cond(Ms))
    e = float(np.abs(sol['z'][fr] - x[:nu]).max() / np.abs(x[:nu]).max())
    say('T1_deflated_equals_reduced', 'PASS' if e <= kap * ct.unit(np.float64) else 'FAIL', rel=e, line=kap * ct.unit(np.float64), factor=sol['rec']['factor'],
        note='line: kappa_2 of the reduced saddle x u (the reduced solve\'s forward-error scale)')
    for nm in ('cv', 'g'):
        try:
            ct.Deflated(sol['S'], dict(d, nulls=[y for y in d['nulls'] if not y['name'].startswith(nm)]), d['lv']); say('T1_drop_%s@plant_stops' % nm, 'MISSED')
        except ct.IndefiniteFactor as ex:
            say('T1_drop_%s@plant_stops' % nm, 'DETECTED', rows=ex.record['rows'][:8])
    S = sol['S']; n_ = S.shape[0]
    for dt in (np.float64, np.float32):
        for j in range(n_):
            Sd = np.empty((n_ + 1,) * 2); Sd[:n_, :n_] = S; Sd[:n_, n_] = S[:, j]; Sd[n_, :n_] = S[j]; Sd[n_, n_] = S[j, j]
            d2 = dict(d, nulls=[dict(y, vec=np.r_[y['vec'], 0.0], mass=None if y['mass'] is None else np.r_[y['mass'], 0.0]) for y in d['nulls']])
            try:
                ct.Deflated(Sd, d2, np.r_[d['lv'], True], dtype=dt); v = 'MISSED'; rr = []
            except ct.IndefiniteFactor as ex:
                rr = ex.record['rows']; v = 'DETECTED' if (j in rr[:2] and n_ in rr[:2]) else 'MISSED'
            say('T1_dup_row_%s@plant_stops' % np.dtype(dt).name, v, row=j, named=rr[:3])
    # T2: two components (block diagonal), each its own sealed region
    CA2, CB2 = law(rng, nu, nd, ma, mb); B2 = sp.block_diag([sp.csr_matrix(np.vstack([CA, CB])), sp.csr_matrix(np.vstack([CA2, CB2]))]).tocsr()
    fr2 = np.r_[fr, fr]; m1 = ma + mb
    sp2 = [dict(name='A', region='M', rows=np.r_[np.arange(ma), m1 + np.arange(ma)], const=np.ones(2 * ma), mass=np.ones(2 * ma)),
           dict(name='B', region='M', rows=np.r_[np.arange(ma, m1), m1 + np.arange(ma, m1)], const=np.ones(2 * mb), mass=np.ones(2 * mb))]
    d2 = ct.declare_nulls(B2, fr2, sp2); k2 = [(x['kind'], x['comp']) for x in d2['nulls']]
    say('T2_two_components', 'PASS' if d2['ncomp'] == 2 and sorted(k2) == [('conservation', 0), ('conservation', 1), ('gauge', 0), ('gauge', 1)] else 'FAIL', nulls=k2)
    zd2 = np.zeros((2 * n, 1)); zd2[nu:n] = rng.standard_normal((nd, 1)); zd2[n + nu:] = rng.standard_normal((nd, 1))
    z2c, r2 = ct.deliver(d2, B2, fr2, zd2, ~fr2); c2 = ct.check(d2, B2, fr2, z2c)
    say('T2_each_delivered', 'PASS' if len(r2) == 2 and max(max(f['over_floor']) for f in c2['functionals']) <= 1 else 'FAIL', n_deliveries=len(r2))
    # T3: an open port on component 1 removes its conservation functional; its gauge stays
    d3 = ct.declare_nulls(B2, fr2, sp2, open_rows=[m1]); k3 = sorted((x['kind'], x['comp']) for x in d3['nulls'])
    say('T3_open_port', 'PASS' if k3 == [('conservation', 0), ('gauge', 0), ('gauge', 1)] else 'FAIL', nulls=k3, sealed=d3['sealed'])
    # T4: zero data on every port: cv is still declared a conservation functional (no data enters the declaration)
    d4 = ct.declare_nulls(B, fr, spaces); c4 = ct.check(d4, B, fr, np.zeros((n, 1)))
    say('T4_structure_not_data', 'PASS' if [x['kind'] for x in d4['nulls']] == ['conservation', 'gauge'] and c4['functionals'][0]['gamma'][0] == 0.0 else 'FAIL')
    nfail = sum(v == 'FAIL' for v in RES); nmiss = sum(v == 'MISSED' for v in RES)
    put(stage='summary', n=len(RES), n_fail=nfail, n_missed=nmiss, t_total=round(time.time() - t0, 1), ok=True)
    print(f'SUITE contract_toy: results {len(RES)} fail {nfail} missed {nmiss}', flush=True); sys.exit(1 if (nfail or nmiss) else 0)


if __name__ == '__main__':
    main()
