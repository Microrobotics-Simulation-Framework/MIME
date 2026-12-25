"""w2 (rule P, copied unchanged) against the exact reference a2.  Use: at2.py BODY FAMILY [NPOSE] [SEED]
BODY: box disc fin bean film.  FAMILY: R V L T G (G: film gaps), or 'plant' (control)."""
import sys
from fractions import Fraction as Fr
import numpy as np
import w2
import a2

GQ = 2.0 ** 40


def closed(polys):
    """Coefficients on a 2^-40 grid, ends made equal exactly: a closed chain in exact arithmetic."""
    polys = [(np.round(np.asarray(a, float) * GQ) / GQ, np.round(np.asarray(b, float) * GQ) / GQ) for a, b in polys]
    n = len(polys)
    ev = lambda c, s: float(sum(Fr(float(ck)) * s ** k for k, ck in enumerate(c)))
    J = [(ev(a, -1), ev(b, -1)) for a, b in polys]
    out = []
    for k, ab in enumerate(polys):
        new = []
        for ax in (0, 1):
            c = ab[ax].copy()
            ea = J[k][ax] - ev(c, -1); eb = J[(k + 1) % n][ax] - ev(c, 1)
            c[0] += (ea + eb) / 2; c[1] += (eb - ea) / 2
            assert ev(c, -1) == J[k][ax] and ev(c, 1) == J[(k + 1) % n][ax]
            new.append(c)
        out.append(tuple(new))
    return out


class Bean:
    def __init__(self, t0, t1):
        self.t0, self.t1 = t0, t1

    def body(self, s):
        t = 0.5 * (self.t0 + self.t1) + 0.5 * (self.t1 - self.t0) * s
        r = 2 + 0.6 * np.cos(2 * t) + 0.35 * np.sin(3 * t)
        return r * np.cos(t), r * np.sin(t)


def shape(name, off=(0.0, 0.0), R=2.3):
    if name == 'box':
        v = [(-1.5, -0.75), (1.5, -0.75), (1.5, 0.75), (-1.5, 0.75)]
        P = [w2.seg(v[k], v[(k + 1) % 4]) for k in range(4)]; d = 1
    elif name == 'disc':
        P = [w2.to_poly(w2.Arc(0, 0, R, R, 2 * np.pi * k / 4, 2 * np.pi * (k + 1) / 4), 8) for k in range(4)]; d = 8
    elif name == 'fin':
        P = w2.body('fin', 'P', 8); d = 8
    elif name == 'bean':
        P = [w2.to_poly(Bean(2 * np.pi * k / 8, 2 * np.pi * (k + 1) / 8), 8) for k in range(8)]; d = 8
    polys = []
    for p in P:
        cx = np.array(p.cx, float); cy = np.array(p.cy, float)
        cx[0] += off[0]; cy[0] += off[1]
        polys.append((cx, cy))
    return closed(polys), d


def bodies(name, gap=None):
    """List of chains (each a closed list of coefficient pairs) and the Gauss count for w2."""
    if name == 'film':
        A, d = shape('disc', (-1.5, 0.0), 2.3)
        dist = 2.3 + 1.6 + gap
        B, _ = shape('disc', (-1.5 + dist * np.cos(0.3), dist * np.sin(0.3)), 1.6)
        return [A, B], 14
    ch, d = shape(name)
    return [ch], (3 * d + 2) // 2 + 1


def run_w2(chains, m, c, phi, plant=None):
    gs = [w2.Geo([w2.Poly(a, b) for a, b in ch], c, phi, m, plant=plant if k == 0 else None) for k, ch in enumerate(chains)]
    f = lambda nm: sum(np.real(getattr(g, nm)) for g in gs)
    return dict(Ax=f('Ax'), Ay=f('Ay'), Ldx=f('Ldx'), Ldy=f('Ldy'), Dx=f('Dx'), Dy=f('Dy'),
                cut=sum(g.npts for g in gs) > 0, ncut=sum(len(g.cuts) for g in gs)), gs


def ext(chains, phi):
    v = [1e9, -1e9, 1e9, -1e9]; arg = [None] * 4
    ca, sa = np.cos(phi), np.sin(phi)
    for ch in chains:
        for a, b in ch:
            s = np.linspace(-1, 1, 4001)
            X = np.polynomial.chebyshev.chebval(s, a); Y = np.polynomial.chebyshev.chebval(s, b)
            x = ca * X - sa * Y; y = sa * X + ca * Y
            v = [min(v[0], x.min()), max(v[1], x.max()), min(v[2], y.min()), max(v[3], y.max())]
    return v


def poses(name, fam, n, rng, chains):
    out = []
    if fam == 'R' or fam == 'G':
        for k in range(n):
            out.append(((10 + rng.uniform(-.5, .5), 10 + rng.uniform(-.5, .5)), rng.uniform(0, 2 * np.pi), 'r%d' % k))
    elif fam == 'V':                         # first joint of the chain on a lattice vertex, and a few ulp off
        a, b = chains[0][0]
        jx = float(sum(ck * (-1) ** k for k, ck in enumerate(a))); jy = float(sum(ck * (-1) ** k for k, ck in enumerate(b)))
        for k in range(n):
            phi = rng.uniform(0, 2 * np.pi) if k else 0.0
            cx = 12.0 - (np.cos(phi) * jx - np.sin(phi) * jy); cy = 11.0 - (np.sin(phi) * jx + np.cos(phi) * jy)
            for u in (-2, -1, 0, 1, 2):
                for w in (-1, 0, 1):
                    out.append(((cx + u * np.spacing(cx), cy + w * np.spacing(cy)), phi, 'v%d_%d_%d' % (k, u, w)))
    elif fam == 'L':                         # box sides on lattice lines (x = 9, 12; y = 11), and near
        ulp = np.spacing(10.5)
        for dl in (0.0, ulp, -ulp, 2 * ulp, -2 * ulp, 1e-12, -1e-12, 1e-9, -1e-9, 1e-6, -1e-6):
            out.append(((10.5 + dl, 10.25), 0.0, 'x%g' % dl))
            out.append(((10.5 + dl, 10.25 + dl), 0.0, 'xy%g' % dl))
            out.append(((10.5 + dl, 10.25 - dl), 0.0, 'x-y%g' % dl))
        for ph in (1e-15, -1e-15, 1e-13, -1e-13, 1e-9, -1e-9, 1e-6, np.pi / 2, np.pi, np.pi / 2 + 1e-13):
            out.append(((10.5, 10.25), ph, 'phi%g' % ph))
            out.append(((10.5 + ulp, 10.25), ph, 'phi%g+' % ph))
    elif fam == 'T':                         # tips of the body poking a small distance over a line
        for k in range(n):
            phi = np.pi / 4 if (name == 'box' and k == 0) else rng.uniform(0, 2 * np.pi)
            x0, x1, y0, y1 = ext(chains, phi)
            for dl in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
                out.append(((13.0 + dl - x1, 10 + rng.uniform(-.4, .4)), phi, 'xmax%g' % dl))
                out.append(((10 + rng.uniform(-.4, .4), 7.0 - dl - y0), phi, 'ymin%g' % dl))
                out.append(((13.0 - dl - x1, 13.0 - dl - y1), phi, 'near%g' % dl))
    return out


BINS = [-18, -16, -14, -12, -10, -8, -6, -4, -2, 0]


def main():
    name, fam = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    rng = np.random.default_rng(seed)
    gaps = [None]
    if name == 'film':
        gaps = [1e-3, 1e-6, 1e-9]
    tot = dict(pose=0, cuts=0, cells=0, refclo=0.0, wrong=0, ghostcut=0, lostcut=0, neg_body=0, neg_fluid=0, neg_dry=0, neg_wet=0,
               ghost_out=0, ghost_in=0, uncut=0)
    amax = dict(Ax=0.0, Ay=0.0, Ldx=0.0, Ldy=0.0, Dx=0.0, Dy=0.0, clo=0.0)
    relclo = {b: [0.0, 0.0, 0] for b in BINS}     # by decade of the piece: worst closure / piece, worst area error / piece, count
    relwall = {b: [0.0, 0] for b in BINS}
    least = [0.0, 0.0, 0.0, 0.0]
    bytag = {}
    for gap in gaps:
        chains, m = bodies(name, gap)
        if fam == 'plant':
            control(name, chains, m, n, rng); return
        for (c, phi, tag) in poses(name, 'R' if fam == 'G' else fam, n, rng, chains):
            w, _ = run_w2(chains, m, c, phi)
            r = a2.Ref(chains, c, np.cos(phi), np.sin(phi))
            tot['pose'] += 1; tot['cuts'] += r.ncut
            rc = max(abs(float(v)) for v in (r.Ax - r.Ay).ravel()); tot['refclo'] = max(tot['refclo'], rc)
            d = {k: a2.diff(w[k], getattr(r, k)) for k in ('Ax', 'Ay', 'Ldx', 'Ldy', 'Dx', 'Dy')}
            for k in d:
                amax[k] = max(amax[k], np.abs(d[k]).max())
            key = tag.lstrip('xyminaer-') if fam == 'T' else ''
            bt = bytag.setdefault(key, [0.0, 0.0])
            bt[0] = max(bt[0], np.abs(d['Ax']).max(), np.abs(d['Ay']).max())
            bt[1] = max(bt[1], max(np.abs(d[k]).max() for k in ('Ldx', 'Ldy', 'Dx', 'Dy')))
            clo = np.abs(w['Ax'] - w['Ay']); amax['clo'] = max(amax['clo'], clo.max())
            bad = np.zeros(clo.shape, bool)
            for k in d:
                bad |= np.abs(d[k]) > 1e-12
            tot['wrong'] += int(bad.sum())
            tot['ghostcut'] += int((w['cut'] & ~r.wall).sum()); tot['lostcut'] += int((~w['cut'] & r.wall).sum())
            A = a2.fl(r.Ax); Lx = a2.fl(r.Ldx); Ly = a2.fl(r.Ldy)
            exact0 = np.array([[v == 0 for v in row] for row in r.Ax]); exact1 = np.array([[v == 1 for v in row] for row in r.Ax])
            unc = ~r.wall
            tot['uncut'] += int(unc.sum())
            tot['ghost_out'] += int((unc & exact0 & ((w['Ax'] != 0) | (w['Ay'] != 0))).sum())
            tot['ghost_in'] += int((unc & exact1 & ((w['Ax'] != 1) | (w['Ay'] != 1))).sum())
            tot['neg_body'] += int(((np.minimum(w['Ax'], w['Ay']) < 0) & (A >= 0)).sum())
            tot['neg_fluid'] += int(((np.maximum(w['Ax'], w['Ay']) > 1) & (A <= 1)).sum())
            tot['neg_dry'] += int(((w['Ldx'] < 0) & (Lx >= 0)).sum() + ((w['Ldy'] < 0) & (Ly >= 0)).sum())
            tot['neg_wet'] += int(((w['Ldx'] > 1) & (Lx <= 1)).sum() + ((w['Ldy'] > 1) & (Ly <= 1)).sum())
            least = [min(least[0], w['Ax'].min(), w['Ay'].min()), min(least[1], (1 - w['Ax']).min(), (1 - w['Ay']).min()),
                     min(least[2], w['Ldx'].min(), w['Ldy'].min()), min(least[3], (1 - w['Ldx']).min(), (1 - w['Ldy']).min())]
            N = A.shape[0]
            for i in range(N):
                for j in range(N):
                    if not r.wall[i, j]:
                        continue
                    tot['cells'] += 1
                    b = r.Ax[i, j]; f = 1 - b
                    p = min(v for v in (b, f) if v > 0) if (b > 0 or f > 0) else None
                    if p is not None and b > 0 and f > 0:
                        e = int(np.floor(np.log10(float(p)) / 2) * 2); e = max(-18, min(-2, e))
                        relclo[e][0] = max(relclo[e][0], clo[i, j] / float(p))
                        relclo[e][1] = max(relclo[e][1], max(abs(d['Ax'][i, j]), abs(d['Ay'][i, j])) / float(p))
                        relclo[e][2] += 1
                    ch = float((r.Dx[i, j] ** 2 + r.Dy[i, j] ** 2)) ** 0.5
                    if ch > 0:
                        e = int(np.floor(np.log10(ch) / 2) * 2); e = max(-18, min(0, e))
                        relwall[e][0] = max(relwall[e][0], max(abs(d['Dx'][i, j]), abs(d['Dy'][i, j])) / ch)
                        relwall[e][1] += 1
    hd = 'A2 %s %s seed %d' % (name, fam, seed)
    print(hd, '| poses %(pose)d cuts %(cuts)d cells with wall %(cells)d | reference own closure %(refclo).1e | WRONG %(wrong)d | cut flag without wall %(ghostcut)d, wall without flag %(lostcut)d' % tot)
    print(hd, '| abs worst: Ax %(Ax).1e Ay %(Ay).1e Ldx %(Ldx).1e Ldy %(Ldy).1e Dx %(Dx).1e Dy %(Dy).1e | closure %(clo).1e' % amax)
    print(hd, '| signs: body < 0: %(neg_body)d, fluid < 0: %(neg_fluid)d, dry < 0: %(neg_dry)d, wet < 0: %(neg_wet)d | cells without wall %(uncut)d: outside not 0: %(ghost_out)d, inside not 1: %(ghost_in)d' % tot,
          '| least body %.1e fluid %.1e dry %.1e wet %.1e' % tuple(least))
    print(hd, '| piece decade: closure/piece, error/piece, n :', '  '.join('1e%d: %.1e %.1e %d' % (b, v[0], v[1], v[2]) for b, v in relclo.items() if v[2]))
    print(hd, '| chord decade: wall number error/chord, n :', '  '.join('1e%d: %.1e %d' % (b, v[0], v[1]) for b, v in relwall.items() if v[1]))


    if fam == 'T':
        print(hd, '| by distance over the line: worst area error, worst face or wall number error :',
              '  '.join('%s: %.1e %.1e' % (k, v[0], v[1]) for k, v in bytag.items()))


def control(name, chains, m, n, rng):
    for size in (1e-9, 1e-12):
        seen = 0; clean = 0; big = 0
        for k in range(n):
            c = (10 + rng.uniform(-.5, .5), 10 + rng.uniform(-.5, .5)); phi = rng.uniform(0, 2 * np.pi)
            r = a2.Ref(chains, c, np.cos(phi), np.sin(phi))
            w0, gs = run_w2(chains, m, c, phi)
            idx = int(rng.integers(len(gs[0].cuts)))
            w1, _ = run_w2(chains, m, c, phi, plant=(idx, size))
            worst = lambda w: max(np.abs(a2.diff(w[q], getattr(r, q))).max() for q in ('Ax', 'Ay', 'Ldx', 'Ldy', 'Dx', 'Dy'))
            e1 = worst(w1); e0 = worst(w0)
            seen += e1 > 1e-12; clean += e0 > 1e-12; big += e1 > 1e-14
        print('A2CTL %s plant %g: flagged over 1e-12: %d of %d ; over 1e-14: %d ; clean poses flagged %d' % (name, size, seen, n, big, clean))


if __name__ == '__main__':
    main()
