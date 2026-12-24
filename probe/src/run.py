"""python run.py POSE GAP OUT [h L m]: one case, all measures, one json."""
import json, math, sys, time, resource
import numpy as np
from geom import Rig, pose, f_exact
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, count, direct, least_value


def main(p, gap, out, h=1.0, L=3, m=3.0, dense=False):
    t0 = time.time()
    log = lambda *a: print('[%6.1f]' % (time.time() - t0), *a, flush=True)
    ecc = {0.03: 3.97, 0.01: 3.99, 0.1: 3.9}[gap]
    rig = Rig(*pose(p), ecc, h, L, m)
    dc = Disc(rig)
    dc.assemble()
    lv = dc.leaves
    vol = sum(l.vol for l in lv)
    small = min(lv, key=lambda l: l.vol / l.h**3)
    rec = dict(pose=p, gap=gap, ecc=ecc, h=h, L=L, m=m, regions=[[list(map(int, o)), int(n)] for o, n in zip(rig.o, rig.n)],
               unknowns=dc.n, rows=4 * len(lv), pieces=len(lv), pieces_by_level=[sum(l.k == k for l in lv) for k in range(L + 1)],
               cells_without_points=dc.drywet, smallest_piece=dict(volume=small.vol, share_of_cell=small.vol / small.h**3, level=small.k),
               smallest_volume=min(l.vol for l in lv), volume=vol, volume_exact=4 / 3 * math.pi * (343 - 27))
    rec['volume_relative_error'] = vol / rec['volume_exact'] - 1
    rec['joined_pairs'] = len(dc.edges)
    rec['data_sum_over_size'] = float(np.abs(dc.one @ dc.Graw).max() / np.linalg.norm(dc.Graw))
    log('pieces', rec['pieces_by_level'], 'unknowns', dc.n, 'smallest', rec['smallest_piece'], 'volume', rec['volume_relative_error'])
    sv = Solver(dc, log)
    S = Sys(sv)
    rec['one_B'] = float(abs(S.BT @ dc.one).max())
    rec['levels'], rec['last_level'], rec['bytes'] = sv.stats, sv.last, sv.bytes()
    log('bytes', rec['bytes']['total'])
    U, pr, H = block_cg(S, dc.F, dc.G, log=log)
    rec['steps_whole'], rec['steps_scaled'], rec['steps_run'] = count(H, 'whole'), count(H, 'scaled'), len(H) - 1
    rec['history'] = [dict(whole=x['whole'], scaled=x['scaled'], rows=x['rows']) for x in H]
    rec['rows_left_start'], rec['rows_left_worst'] = H[0]['rows'], max(x['rows'] for x in H)
    write(rec, out)
    # single CG a column
    _, _, H1 = block_cg(S, dc.F, dc.G, limit=60, block=False, keep=False)
    rec['single_cg'] = dict(steps_whole=count(H1, 'whole'), steps_scaled=count(H1, 'scaled'), steps_run=len(H1) - 1, last_whole=H1[-1]['whole'])
    log('single', rec['single_cg'])
    # white loads, least values
    rec['white'], rec['least_value'] = [], []
    for s in (1, 2):
        g = np.random.default_rng(s)
        zu, zp = g.standard_normal(dc.n)[:, None], dc.pj(g.standard_normal(4 * len(lv)))[:, None]
        F, G = S.K(zu) + S.BT @ zp, dc.pj(S.B @ zu)
        _, _, Hw = block_cg(S, F, G, limit=60, block=False, keep=False)
        rec['white'].append(dict(seed=s, steps_whole=count(Hw, 'whole'), steps_scaled=count(Hw, 'scaled'), last_whole=Hw[-1]['whole'],
                                 start_rows=Hw[0]['rows'], worst_rows=max(x['rows'] for x in Hw)))
    for s in (1, 2):
        rec['least_value'].append(least_value(S, s))
    log('white', rec['white'], 'least', rec['least_value'])
    write(rec, out)
    if dense:
        rec['dense'] = dense_eigs(S)
        log('dense', rec['dense'])
    # direct
    Ud, pd, info = direct(S, dc.F, dc.G, log)
    rec['direct'] = info
    D0 = dc.D0

    def Er(U):
        DU = S.l.Dx(U)
        c = dc.F.T @ U
        return D0 - c - c.T + DU.T @ DU
    Ed = Er(Ud)
    Rd = D0 - dc.F.T @ Ud - dc.G.T @ pd
    Ds = 0.5 * (Ed + Ed.T)
    nD = np.linalg.norm(Ds)
    E = Er(U)
    R = D0 + H[-1]['R']
    rec['drag_direct'], rec['drag_loop'], rec['drag_reaction'], rec['lift_energy'] = Ds.tolist(), E.tolist(), R.tolist(), D0.tolist()
    rec['drag_loop_against_direct'] = np.linalg.norm(E - Ds) / nD
    rec['reaction_against_direct'] = np.linalg.norm(R - Ds) / nD
    rec['direct_reaction_against_energy'] = np.linalg.norm(Rd - Ds) / nD
    rec['direct_rows_left'] = float((np.linalg.norm(dc.pj(S.B @ Ud) - dc.G, axis=0) / np.linalg.norm(dc.G, axis=0)).max())
    rec['asymmetry'] = dict(energy=np.linalg.norm(E - E.T) / 2 / nD, reaction=np.linalg.norm(R - R.T) / 2 / nD)
    rec['least_eig_drag'] = float(np.linalg.eigvalsh(0.5 * (E + E.T))[0] / nD)
    dDs = S.l.Dx(Ud)
    nU = np.linalg.norm(dDs, axis=0)
    rec['energy_error'] = float((np.linalg.norm(S.l.Dx(U) - dDs, axis=0) / nU).max())
    rec['energy_error_steps'] = [float((np.linalg.norm(S.l.Dx(x['U']) - dDs, axis=0) / nU).max()) for x in H]
    N = rec['steps_whole'] or rec['steps_scaled'] or rec['steps_run']
    rec['stopped'] = []
    for s in (0.25, 0.5, 0.75):
        k = math.ceil(s * N)
        e = np.linalg.eigvalsh(0.5 * (H[k]['E'] + H[k]['E'].T) + D0 - Ds) / nD
        rec['stopped'].append(dict(share=s, step=k, over=float(e[-1]), under=float(min(e[0], 0))))
    Fx = f_exact(ecc)
    rec['exact_drag'] = Fx
    rec['excess_percent'] = 100 * (float(rig.d @ Ds[:3, :3] @ rig.d) / Fx - 1)
    rec['seconds'] = time.time() - t0
    rec['peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write(rec, out)
    log('done', {k: rec[k] for k in ('steps_whole', 'steps_scaled', 'steps_run', 'drag_loop_against_direct', 'reaction_against_direct',
                                     'asymmetry', 'energy_error', 'excess_percent', 'stopped', 'rows_left_start', 'rows_left_worst', 'peak_bytes')})


def dense_eigs(S):
    """all eigenvalues of (cycle K) on the kernel of the rows: the nonzero ones of D C D' on the kernel basis."""
    n = S.l.n
    B = S.B.toarray()
    d = 1 / np.sqrt(S.sv.dc.diag)
    sv, Vt = np.linalg.svd(B * d)[1:]
    rk = int((sv > 1e-11 * sv[0]).sum())
    N = d[:, None] * Vt[rk:].T                                  # kernel basis
    Q, R = np.linalg.qr(S.l.Dx(N))
    Yk = np.linalg.solve(R.T, N.T).T                             # K-orthonormal kernel basis
    KY = S.K(Yk)
    M = KY.T @ S.sv.cycle(KY)
    e = np.linalg.eigvalsh(0.5 * (M + M.T))
    Xf = S.sv.cycle(KY[:, :6])
    return dict(n=n, kernel=n - rk, rows_rank=rk, least=float(e[0]), top=float(e[-1]), asym=float(abs(M - M.T).max()),
                next_least=[float(x) for x in e[:5]], leaves_kernel=float(abs(S.B @ Xf).max()))


def write(rec, out):
    with open(out, 'w') as f:
        json.dump(rec, f, indent=1, default=lambda o: o.item())


if __name__ == '__main__':
    a = sys.argv
    if len(a) > 4:
        main(int(a[1]), float(a[2]), a[3], float(a[4]), int(a[5]), float(a[6]), dense='dense' in a)
    else:
        main(int(a[1]), float(a[2]), a[3])
