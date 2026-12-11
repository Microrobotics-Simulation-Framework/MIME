#!/usr/bin/env python3
"""quad: every quadrature table the engine uses (F0's request, 10 Dec). For each rule: (1) the weights sum to the reference measure
(sum by math.fsum, relative error); (2) every monomial up to the rule's stated degree integrates exactly (error over sum |w f|);
(3) the control: one degree past the stated one must NOT be exact (the metric can fail). Plants: all weights x (1 - 1e-15) (the 2-D
toy's Dunavant case), one weight x (1 + 1e-12), one point moved by 1e-12. Lines from suite/lines_quad.json (10x the floor, measured
on the unplanted tables); with no file every value is MEASURED. usage: python -I -B suite/quad.py <out.jsonl>"""
import os, sys, json, math, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np   # noqa: E402
import numpy.polynomial.legendre as npl   # noqa: E402
from engine import rt, core, geo as g   # noqa: E402,F401
import s3h80 as m   # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
LP = os.path.join(HERE, 'lines_quad.json'); LINES = json.load(open(LP)) if os.path.exists(LP) else {}


def tensor(x, w, dim):
    P = np.array(list(itertools.product(x, repeat=dim))); W = np.array([math.prod(t) for t in itertools.product(w, repeat=dim)])
    return P, W


def rules():
    """(name, points, weights, domain, measure, stated degree, degree kind): every table on the engine's path"""
    out = []
    for n in (3, 4, 5, 8, 16, 24, 32, 41, 48):            # 1-D Gauss-Legendre: 3, 4, 5 the hex and face rules; 8 the Duffy tet; 16, 24, 32
        x, w = npl.leggauss(n)                            # H80's ball and sphere (sph_rules); 41 'march' polar, 48 mid_flux's polar
        out.append((f'gl1d_{n}', x[:, None], w, 'cube', 2.0, 2 * n - 1, 'axis', n <= 16))
    R5 = m.rule(5); out.append(('hex_rule5 (m.rule(5): storage rule, calibrate, dg_basis)', R5['xi'], R5['W'], 'cube', 8.0, 9, 'axis'))
    P, W = tensor(*npl.leggauss(5), 2); out.append(('face_gl5x5 (skin, DG faces)', P, W, 'cube', 4.0, 9, 'axis'))
    P, W = tensor(g.GL3x, g.GL3w, 2); out.append(('face_gl3x3 (walls)', P, W, 'cube', 4.0, 5, 'axis'))
    # ref_faces' sub-face rule: GL3 mapped to a half square ([-1, 0]^2 here), weights / 4
    t1, t2 = np.meshgrid(-1 + (g.GL3x + 1) / 2, -1 + (g.GL3x + 1) / 2, indexing='ij')
    out.append(('subface_gl3 (Gram sub-faces)', np.c_[t1.ravel(), t2.ravel()], np.outer(g.GL3w, g.GL3w).ravel() / 4, 'half', 1.0, 5, 'axis'))
    x3, w3 = npl.leggauss(3); P, W = tensor(x3, w3, 3); out.append(('hex_gl3 (gap2 synthetic)', P, W, 'cube', 8.0, 5, 'axis'))
    for k in ('ext', 'numpy'):
        g.set_quad(k); tag = '' if k == 'ext' else ' CTL_numpy'
        out.append((f'tet8{tag} (Duffy, out_moments)', g.TETP, g.TETW, 'tet', 1 / 6, 13, 'total'))
        out.append((f'tri5{tag} (Duffy, rim pieces, poly_rule)', g.TRIP, g.TRIW, 'tri', 0.5, 8, 'total'))
    g.set_quad('ext')
    Qv, Wv, Ns, Ws = m.sph_rules()                        # H80 read-outs only (s3h80.py:2739); polar axis x, trapezoid in phi
    out.append(('ball_sph_rules (H80 read-out: GL16 r, GL24 mu, trapezoid 48)', Qv, Wv, 'ball', 4 * math.pi / 3, 29, 'total', False))   # r^32 on [0, 1] carries 2^-32: next-degree error ~5e-18
    out.append(('sphere_sph_rules (H80 read-out: GL32 mu, trapezoid 64)', Ns, Ws, 'sphere', 4 * math.pi, 63, 'total', False))
    return [r if len(r) == 8 else r + (True,) for r in out]


def dfact(k):
    return 1 if k <= 0 else k * dfact(k - 2)


def exact(dom, a):
    """the exact integral of prod x_i^a_i over the domain (float of an exact rational)"""
    if dom == 'cube':
        return math.prod(0.0 if k % 2 else 2.0 / (k + 1) for k in a)
    if dom in ('ball', 'sphere'):                         # 4 pi (a-1)!!(b-1)!!(c-1)!! / (a+b+c+1)!!; the ball divides by a+b+c+3
        if any(k % 2 for k in a):
            return 0.0
        S = 4 * math.pi * math.prod(dfact(k - 1) for k in a) / dfact(sum(a) + 1)
        return S if dom == 'sphere' else S / (sum(a) + 3)
    if dom == 'half':                                     # [-1, 0]^2
        return math.prod(((-1) ** k) / (k + 1) for k in a)
    s = sum(a); d = len(a)
    return math.prod(math.factorial(k) for k in a) / math.factorial(s + d)   # unit simplex: a!b!(c!)/(|a|+d)!


def monos(dim, deg, kind):
    if kind == 'axis':
        return [a for a in itertools.product(range(deg + 1), repeat=dim)]
    return [a for a in itertools.product(range(deg + 1), repeat=dim) if sum(a) <= deg]


def check(P, W, dom, meas, deg, kind):
    se = abs(math.fsum(W) - meas) / meas; de = 0.0
    for a in monos(P.shape[1], deg, kind):
        f = np.prod(P ** np.array(a), axis=1); I = exact(dom, a)
        de = max(de, abs(math.fsum(W * f) - I) / max(math.fsum(np.abs(W * f)), 1e-300))
    nxt = [a for a in monos(P.shape[1], deg + 1, kind) if (max(a) if kind == 'axis' else sum(a)) == deg + 1]
    ce = max(abs(math.fsum(W * np.prod(P ** np.array(a), axis=1)) - exact(dom, a)) / max(math.fsum(np.abs(W * np.prod(P ** np.array(a), axis=1))), 1e-300) for a in nxt)
    return se, de, ce


def verdict(name, val, plant=False, rule=None):
    ln = LINES.get(rule, {}).get(name) if rule else LINES.get(name)
    if ln is None:
        return 'MEASURED'
    bad = val > ln
    return ('DETECTED' if bad else 'MISSED') if plant else ('FAIL' if bad else 'PASS')


def main():
    rt.start(dict(tag='quad'), sys.argv[1], echo=False); worst = dict(sum=0.0, deg=0.0); res = []
    for (nm, P, W, dom, meas, deg, kind, ctl) in rules():
        se, de, ce = check(P, W, dom, meas, deg, kind); worst['sum'] = max(worst['sum'], se); worst['deg'] = max(worst['deg'], de)
        v1, v2 = verdict('quad_sum', se, rule=nm), verdict('quad_degree', de, rule=nm); vc = ('DETECTED' if ce > 1e3 * max(de, 1e-16) else 'MISSED') if ctl else 'NONDISCRIMINATING'
        rt.put(stage='quad_rule_floor', rule=nm, sum=se, deg=de, ok=True)
        rt.put(stage='quad', rule=nm, n=int(len(W)), measure=meas, degree=deg, kind=kind, sum_rel=se, degree_rel=de, next_degree_rel=ce,
               sum_verdict=v1, degree_verdict=v2, control_next_degree=vc, ok=True)
        print(f'TEST quad {nm}: sum {se:.2e} {v1}; degree {deg} {de:.2e} {v2}; degree {deg + 1} control {ce:.2e} {vc}', flush=True)
        res += [v1, v2, vc]
        k = int(np.argmax(W)); Wk = W.copy(); Wk[k] *= 1 + 1e-12; Pk = P.copy(); Pk[k] += 1e-12     # the largest weight: above resolution
        for pn, (Pp, Wp) in (('weights_x(1-1e-15)', (P, W * (1 - 1e-15))), ('largest_weight_x(1+1e-12)', (P, Wk)),
                             ('its_point_+1e-12', (Pk, W))):
            sp_, dp_, _ = check(Pp, Wp, dom, meas, deg, kind)
            vs, vd = verdict('quad_sum', sp_, True, rule=nm), verdict('quad_degree', dp_, True, rule=nm)
            det = 'DETECTED' if 'DETECTED' in (vs, vd) else ('MEASURED' if vs == 'MEASURED' else 'MISSED')
            rt.put(stage='quad_plant', rule=nm, plant=pn, sum_rel=sp_, degree_rel=dp_, verdict=det, ok=True)
            print(f'PLANT quad {nm} {pn}: sum {sp_:.2e} degree {dp_:.2e} {det}', flush=True); res.append(det)
    rt.put(stage='quad_floor', **worst, ok=True)
    nf = sum(v in ('FAIL', 'MISSED') for v in res)
    print(f'SUITE quad: rules {len(rules())}; fails+misses {nf}; floors sum {worst["sum"]:.2e} degree {worst["deg"]:.2e}', flush=True)
    sys.exit(1 if nf else 0)


if __name__ == '__main__':
    main()
