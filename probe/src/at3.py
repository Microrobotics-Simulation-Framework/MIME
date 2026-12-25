"""w3 (flat triangles, copied unchanged) against the exact reference a3.  Use: at3.py BODY FAMILY [N] [SEED]
BODY: box rod sphere.  FAMILY: R random, L faces on lattice planes and near, E an edge on a lattice line / a corner on a
lattice vertex and near, T corners poking a small distance over a plane."""
import sys
import numpy as np
import w3
import a3

BINS = [-18, -15, -12, -9, -6, -3, 0]


def make(name):
    if name == 'box':
        v, f = w3.box(1.5, 1.0, 0.75)
    elif name == 'rod':
        v, f, _ = w3.finned_rod()
    else:
        v, f = w3.icosphere(1, 2.5)
    return v, f


def rrot(rng):
    return w3.rot(rng.normal(size=3), rng.uniform(0, 2 * np.pi))


def poses(name, fam, n, rng, v):
    out = []
    I = np.eye(3)
    if fam == 'R':
        for k in range(n):
            out.append((7 + rng.uniform(-.5, .5, 3), rrot(rng), 'r'))
    elif fam == 'L':
        c0 = np.array([7.5, 7.0, 6.75]); u = np.spacing(7.5)
        for dl in (0.0, u, -u, 2 * u, 1e-12, -1e-12, 1e-9, -1e-9, 1e-6, -1e-6):
            for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, -1, 1)):
                out.append((c0 + dl * np.array(e, float), I, '%g' % dl))
        for ang in (1e-15, 1e-13, 1e-9, -1e-9, 1e-6):
            for ax in ((0, 0, 1), (1, 0, 0), (1, 1, 1)):
                out.append((c0, w3.rot(ax, ang), 'turn%g' % ang))
                out.append((c0 + u, w3.rot(ax, ang), 'turn%g' % ang))
    elif fam == 'E':
        for k in range(n):
            Q = w3.rot((1, 0, 0), rng.uniform(0, 2 * np.pi)) if k % 2 == 0 else rrot(rng)
            p = Q @ v[int(rng.integers(len(v)))]
            c = np.array([7.3 if k % 2 == 0 else 8.0 - p[0], 8.0 - p[1], 7.0 - p[2]])
            if k % 2:
                c[0] = 8.0 - p[0]
            for du in (-2, -1, 0, 1, 2):
                for dw in (-1, 0, 1):
                    out.append((c + np.array([0.0, du * np.spacing(c[1]), dw * np.spacing(c[2])]), Q, 'e'))
    elif fam == 'T':
        for k in range(n):
            Q = rrot(rng)
            x = v @ Q.T
            for dl in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
                c = 7 + rng.uniform(-.4, .4, 3); c[0] = 9.0 + dl - x[:, 0].max()
                out.append((c, Q, '%g' % dl))
                c = c.copy(); c[1] = 9.0 - dl - x[:, 1].max(); c[2] = 5.0 + dl - x[:, 2].min()
                out.append((c, Q, '%g' % dl))
    return out


def main():
    name, fam = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    rng = np.random.default_rng(seed)
    v, f = make(name)
    if fam == 'plant':
        for dl in (1e-9, 1e-12):
            seen = 0; clean = 0
            for _ in range(n):
                c = 7 + rng.uniform(-.5, .5, 3); Q = rrot(rng)
                r = a3.Ref3(v @ Q.T + c, f)
                def worst(g):
                    return max(max(np.abs(a3.diff(g.V[a].real, r.V[0])).max() for a in range(3)),
                               max(np.abs(a3.diff(g.dry[a].real, r.dry[a])).max() for a in range(3)), np.abs(a3.diff(g.S.real, r.S)).max())
                d = rng.normal(size=3); d = dl * d / np.linalg.norm(d)
                seen += worst(w3.Geo3(v, f, c, Q, crack=(int(rng.integers(len(f))), int(rng.integers(3)), d))) > 1e-13
                clean += worst(w3.Geo3(v, f, c, Q)) > 1e-13
            print('A3CTL %s one corner of one triangle moved by %g: flagged (over 1e-13) %d of %d ; clean flagged %d' % (name, dl, seen, n, clean))
        return
    tot = dict(pose=0, cells=0, wrong=0, ghostcut=0, lostcut=0, neg_body=0, neg_fluid=0, neg_dry=0, neg_wet=0, ghost_out=0,
               ghost_in=0, uncut=0, refclo=0.0, poly=0)
    amax = dict(V=0.0, dry=0.0, S=0.0, M=0.0, clo=0.0)
    rel = {b: [0.0, 0.0, 0] for b in BINS}
    bytag = {}
    for (c, Q, tag) in poses(name, fam, n, rng, v):
        g = w3.Geo3(v, f, c, Q)
        x = v @ Q.T + c
        r = a3.Ref3(x, f)
        tot['pose'] += 1; tot['poly'] += int(g.npoly.sum())
        tot['refclo'] = max(tot['refclo'], max(abs(float(q)) for q in (r.V[0] - r.V[1]).ravel()),
                            max(abs(float(q)) for q in (r.V[0] - r.V[2]).ravel()))
        dV = [a3.diff(g.V[a].real, r.V[0]) for a in range(3)]
        dD = [a3.diff(g.dry[a].real, r.dry[a]) for a in range(3)]
        dS = a3.diff(g.S.real, r.S)
        dM = a3.diff(np.stack([g.M[..., a, a].real for a in range(3)], -1), r.Md)
        eV = np.max(np.abs(dV), 0); eD = np.max(np.abs(dD), 0)
        amax['V'] = max(amax['V'], eV.max()); amax['dry'] = max(amax['dry'], eD.max())
        amax['S'] = max(amax['S'], np.abs(dS).max()); amax['M'] = max(amax['M'], np.abs(dM).max())
        Vw = np.array([a.real for a in g.V]); clo = Vw.max(0) - Vw.min(0); amax['clo'] = max(amax['clo'], clo.max())
        bad = (eV > 1e-12) | (eD > 1e-12) | (np.abs(dS).max(-1) > 1e-12) | (np.abs(dM).max(-1) > 1e-12)
        tot['wrong'] += int(bad.sum())
        bt = bytag.setdefault(tag, [0.0, 0.0, 0])
        bt[0] = max(bt[0], eV.max()); bt[1] = max(bt[1], eD.max(), np.abs(dS).max(), np.abs(dM).max()); bt[2] += int(bad.sum())
        tot['ghostcut'] += int((g.cut & ~r.wall).sum()); tot['lostcut'] += int((~g.cut & r.wall).sum())
        A = a3.fl(r.V[0]); unc = ~r.wall
        ex0 = np.array([q == 0 for q in r.V[0].ravel()]).reshape(A.shape); ex1 = np.array([q == 1 for q in r.V[0].ravel()]).reshape(A.shape)
        tot['uncut'] += int(unc.sum())
        tot['ghost_out'] += int((unc & ex0 & (np.abs(Vw).max(0) != 0)).sum())
        tot['ghost_in'] += int((unc & ex1 & (np.abs(Vw - 1).max(0) != 0)).sum())
        tot['neg_body'] += int(((Vw.min(0) < 0) & (A >= 0)).sum()); tot['neg_fluid'] += int(((Vw.max(0) > 1) & (A <= 1)).sum())
        for a in range(3):
            Dr = a3.fl(r.dry[a])
            tot['neg_dry'] += int(((g.dry[a].real < 0) & (Dr >= 0)).sum()); tot['neg_wet'] += int(((g.dry[a].real > 1) & (Dr <= 1)).sum())
        for idx in zip(*np.nonzero(r.wall)):
            tot['cells'] += 1
            b = r.V[0][idx]; fr = 1 - b
            if b > 0 and fr > 0:
                p = float(min(b, fr))
                e = int(np.floor(np.log10(p) / 3) * 3); e = max(-18, min(-3, e))
                rel[e][0] = max(rel[e][0], clo[idx] / p); rel[e][1] = max(rel[e][1], eV[idx] / p); rel[e][2] += 1
    hd = 'A3 %s %s seed %d' % (name, fam, seed)
    print(hd, '| poses %(pose)d polygons %(poly)d cells with wall %(cells)d | reference own closure %(refclo).1e | WRONG %(wrong)d | cut flag without wall %(ghostcut)d, wall without flag %(lostcut)d' % tot)
    print(hd, '| abs worst: volume %(V).1e dry face %(dry).1e area vector %(S).1e moment %(M).1e | closure of the code %(clo).1e' % amax)
    print(hd, '| signs: body < 0: %(neg_body)d, fluid < 0: %(neg_fluid)d, dry < 0: %(neg_dry)d, wet < 0: %(neg_wet)d | cells without wall %(uncut)d: outside not 0: %(ghost_out)d, inside not 1: %(ghost_in)d' % tot)
    print(hd, '| piece decade: closure/piece, error/piece, n :', '  '.join('1e%d: %.1e %.1e %d' % (b, q[0], q[1], q[2]) for b, q in rel.items() if q[2]))
    print(hd, '| by tag: worst volume error, worst face or wall number error, wrong :', '  '.join('%s: %.1e %.1e %d' % (k, q[0], q[1], q[2]) for k, q in bytag.items()))


if __name__ == '__main__':
    main()
