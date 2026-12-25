"""python run.py OUT key=value ...: one case, one json. See `CASE` for the keys."""
import json, math, sys, time, resource
import numpy as np
from geom import Geo, gauss01
from mesh import Tree, Disc
from levels import Solver, Level
from loop import Sys, block_cg, count, direct, leaks

CASE = dict(kind='ext', rc=.35, rf=.9, tz=.1, dl=.05, nf=1, P=1.0, N=1, ex=.2, ends=.3, h0=.25, nz=4, L=2, sf=.125, sr=.0625, sc=.25, beta=.5,
            split=1, seed=1, limit=40, direct=0, solve=1, fix=0, nq=4, diag=0, cutjoin=0., offy=-1.)


def build(c, log=print):
    h0 = c['h0']
    u = np.random.default_rng(c['seed']).random(4)
    if c['offy'] >= 0:                                                # the axis at this share of a lattice cell
        u[1] = c['offy'] + .5
    rf = c['rf'] if c['nf'] else None
    ax, ay = (u[0] - .5) * h0, (u[1] - .5) * h0
    m = 2 * math.ceil((1 + h0 / 2) / h0)
    if c['kind'] == 'ext':
        geo = Geo('ext', c['rc'], rf, ax, ay, fins=[2 * math.pi * i / max(c['nf'], 1) for i in range(c['nf'])], dl=c['dl'])
        n, org, per = (m, m, c['nz']), (-m * h0 / 2, -m * h0 / 2, 0.), True
    else:
        # below: end plane, `ends` of fluid, `ex` of bare rod, the fin
        cap0 = u[2] * h0 * .9 + .05 * h0
        zb = cap0 + c['ends'] + c['ex']
        cap1 = zb + c['N'] * c['P'] + c['ex'] + c['ends']
        geo = Geo('hel', c['rc'], rf, ax, ay, P=c['P'], tz=c['tz'], N=c['N'], zb=zb, ex=c['ex'], cap0=cap0, cap1=cap1)
        n, org, per = (m, m, math.ceil(cap1 / h0 + 1e-9)), (-m * h0 / 2, -m * h0 / 2, 0.), False

    def lam(X, h):
        d = [np.maximum(q - h * math.sqrt(3) / 2, 0) for q in geo.dists(X)]
        return np.minimum(np.minimum(c['sf'] + c['beta'] * d[0], c['sr'] + c['beta'] * d[1]), c['sc'] + c['beta'] * d[2])
    return geo, Tree(geo, h0, n, org, c['L'], lam, per)


def main(out, c):
    t0 = time.time()
    log = lambda *a: print('[%6.1f]' % (time.time() - t0), *a, flush=True)
    geo, tree = build(c)
    geo.vr = (gauss01(c['nq'] + 2), gauss01(c['nq']))
    Level.fix = c['fix'] == 1
    Level.cutjoin = c['cutjoin']
    rec = dict(case=c, motions=geo.motions)

    def write():
        rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        with open(out, 'w') as f:
            json.dump(rec, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else o.tolist())
    dc = Disc(tree, bool(c['split']))
    share = [v / tree.hk(q[0])**3 for v, q in zip(dc.vol, dc.cells)]
    rec.update(unknowns=3 * dc.mesh.nf, rows=4 * len(dc.cells), pieces=len(dc.cells), by_level=[sum(q[0] == k for q in dc.cells) for k in range(tree.L + 1)],
               cells_with_two_bits=dc.twobit, smallest_share=min(share), volume=sum(dc.vol), lost_face=dc.lost)
    log({k: rec[k] for k in ('unknowns', 'pieces', 'by_level', 'cells_with_two_bits', 'smallest_share', 'volume', 'lost_face')})
    write()
    if not c['solve']:
        return
    dc.assemble()
    rec['data_sum'] = float(np.abs(dc.one @ dc.Graw).max() / np.linalg.norm(dc.Graw))
    log('assembled, data sum', rec['data_sum'])
    sv = Solver(dc, log)
    S = Sys(sv)
    rec['one_B'] = float(abs(S.BT @ dc.one).max())
    rec['levels'], rec['last_level'], rec['bytes'] = sv.stats, sv.last, sv.bytes()
    log('one_B', rec['one_B'], 'bytes', rec['bytes']['total'])
    if c['diag']:
        rec['leaks'] = leaks(S, log)
    U, p, H = block_cg(S, dc.F, dc.G, limit=c['limit'], keep=False, log=log, clean=c['fix'] == 2)
    R, E = dc.D0 + H[-1]['R'], dc.D0 + H[-1]['E']
    rec['steps_whole'], rec['steps_scaled'], rec['steps_run'] = count(H, 'whole'), count(H, 'scaled'), len(H) - 1
    rec['history'] = [dict(whole=x['whole'], scaled=x['scaled'], rows=x['rows'], asym=np.linalg.norm(x['R'] - x['R'].T) / 2 / np.linalg.norm(E)) for x in H]
    nE = np.linalg.norm(E)
    rec.update(E=E.tolist(), R=R.tolist(), asym_E=np.linalg.norm(E - E.T) / 2 / nE, asym_R=np.linalg.norm(R - R.T) / 2 / nE,
               E_against_R=np.linalg.norm(E - R) / nE, least_eig=float(np.linalg.eigvalsh((E + E.T) / 2)[0] / nE), rows_left=H[-1]['rows'],
               period=tree.n[2] * tree.h0)
    if geo.rf:
        # pressure on the two faces of the fin, half way out, at three places
        rm, e = 0.5 * (geo.rc + geo.rf), 1e-6
        rec['faces'] = []
        for a in (.27, .5, .73):
            if geo.kind == 'ext':
                z = a * tree.n[2] * tree.h0
                X = np.array([[geo.ax + rm * math.cos(v), geo.ay + rm * math.sin(v), z] for v in (-geo.dl - e, geo.dl + e)])
                th = 2 * rm * math.sin(geo.dl)
            else:
                v = 2 * math.pi * a
                z = geo.zb + geo.P * a
                X = np.array([[geo.ax + rm * math.cos(v), geo.ay + rm * math.sin(v), z + q * (geo.tz / 2 + e)] for q in (-1, 1)])
                th = geo.tz
            P, hs = dc.pressure(p, X)
            rec['faces'].append(dict(place=a, thickness=th, leaf=hs.tolist(), below=P[0].tolist(), above=P[1].tolist()))
    write()
    log({k: rec[k] for k in ('steps_whole', 'steps_scaled', 'asym_E', 'asym_R', 'E_against_R', 'least_eig', 'rows_left')})
    if c['direct']:
        Ud, pd, info = direct(S, dc.F, dc.G, log)
        DU = S.l.Dx(Ud)
        x = dc.F.T @ Ud
        Ed = dc.D0 - x - x.T + DU.T @ DU
        rec['direct'] = dict(info, E=Ed.tolist(), against_loop=np.linalg.norm(E - Ed) / nE)
        log('direct against loop', rec['direct']['against_loop'])
        write()
    log('E diag', np.diag(E))


if __name__ == '__main__':
    c = dict(CASE)
    for a in sys.argv[2:]:
        k, v = a.split('=')
        c[k] = type(CASE[k])(float(v)) if not isinstance(CASE[k], str) else v
    main(sys.argv[1], c)
