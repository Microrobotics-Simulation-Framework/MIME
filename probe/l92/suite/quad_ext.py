#!/usr/bin/env python3
"""quad_ext (eng84): H80's read-out rules, both arms: 'h80' (H80's own tables, the control) and 'ext' (engine/quad_ext.py: 40
digits, rounded once). For each rule and arm: nodes and weights against the 40-digit values in ulps (1-D rules), the weight sum, the
stated-degree residual (suite/quad.py's check: every monomial, error over sum |w f|, fsum), the next degree (discriminating where
Gauss theory puts its error above 1e-13), and on the ext arm three plants against lines at 2x the ext arm's own floors.
usage: python -I -B suite/quad_ext.py <out.jsonl>"""
import os, sys, math, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np   # noqa: E402
from decimal import Decimal as D   # noqa: E402
from engine import rt   # noqa: E402
from engine import quad_ext as qx   # noqa: E402
import quad as q   # noqa: E402  (suite/quad.py: check, exact, monos)
import s3h80 as m   # noqa: E402


def ulps(a, ref):
    a = np.asarray(a, float).ravel(); return max(float(abs(D(float(v)) - r)) / np.spacing(abs(float(r)) if float(r) != 0 else 1e-300) for v, r in zip(a, ref))


def gl_theory(n):
    """|error| of n-point Gauss on x^(2n) over its integral 2/(2n+1): 2^(2n) (n!)^4 / ((2n)!)^2 (exact integers)"""
    return float(D(2 ** (2 * n) * math.factorial(n) ** 4) / D(math.factorial(2 * n) ** 2))


def main():
    rt.start(dict(tag='quad_ext'), sys.argv[1], echo=False); t0 = time.time()
    rt.put(stage='start', sha={f: hashlib.sha256(open(os.path.join(os.path.dirname(HERE), f), 'rb').read()).hexdigest()[:16] for f in ('engine/quad_ext.py', 'suite/quad_ext.py', 'suite/quad.py')}, ok=True)
    pi_ref = D('3.14159265358979323846264338327950288419716939937510582097494')
    rt.put(stage='pi_check', diff=float(abs(qx.pi40() - pi_ref)), ok=bool(abs(qx.pi40() - pi_ref) < D('1e-45')))
    rules = []
    for n in qx.READOUT_N:
        xr, wr = qx.gl40(n)
        for arm in ('h80', 'ext'):
            x, w = (np.polynomial.legendre.leggauss(n) if arm == 'h80' else qx.gl_ext(n))
            rules.append((f'gl1d_{n}', arm, x[:, None], w, 'cube', 2.0, 2 * n - 1, 'axis', gl_theory(n) > 1e-13,
                          dict(nodes_ulp=ulps(x, xr), weights_ulp=ulps(w, wr), theory_next=gl_theory(n))))
    m._SPH.clear(); H = [a.copy() for a in m.sph_rules()]; E = qx.sph_rules_ext()
    for arm, (Qv, Wv, Ns, Ws) in (('h80', H), ('ext', E)):
        rules.append(('ball_sph_rules', arm, Qv, Wv, 'ball', 4 * math.pi / 3, 29, 'total', False, dict(npts=int(len(Wv)))))
        rules.append(('sphere_sph_rules', arm, Ns, Ws, 'sphere', 4 * math.pi, 63, 'total', False, dict(npts=int(len(Ws)))))
    rt.put(stage='tables', t=round(time.time() - t0, 1), ball_max_point_diff=float(np.abs(H[0] - E[0]).max()), ball_max_wrel_diff=float((np.abs(H[1] - E[1]) / E[1]).max()),
           sphere_max_point_diff=float(np.abs(H[2] - E[2]).max()), sphere_max_wrel_diff=float((np.abs(H[3] - E[3]) / E[3]).max()), ok=True)
    floors = {}; nmiss = 0
    for (nm, arm, P, W, dom, meas, deg, kind, disc, extra) in rules:
        se, de, ce = q.check(P, W, dom, meas, deg, kind); floors[(nm, arm)] = (se, de)
        vc = ('DETECTED' if ce > 1e3 * max(de, 1e-16) else 'MISSED') if disc else 'NONDISCRIMINATING'
        rt.put(stage='quad_ext', rule=nm, arm=arm if arm == 'ext' else 'CTL_h80', n=int(len(W)), degree=deg, sum_rel=se, degree_rel=de, next_degree_rel=ce,
               control_next_degree=vc, **extra, ok=True)
        print(f'RULE {nm} {arm}: sum {se:.2e} degree {deg} {de:.2e} next {ce:.2e} {vc} {extra}', flush=True)
        if arm != 'ext':
            continue
        Ls, Ld = 2 * max(se, 2 ** -53), 2 * max(de, 2 ** -53)
        k = int(np.argmax(W)); Wk = W.copy(); Wk[k] *= 1 + 1e-12; Pk = P.copy(); Pk[k] += 1e-12
        for pn, (Pp, Wp) in (('weights_x(1-1e-15)', (P, W * (1 - 1e-15))), ('largest_weight_x(1+1e-12)', (P, Wk)), ('its_point_+1e-12', (Pk, W))):
            sp_, dp_, _ = q.check(Pp, Wp, dom, meas, deg, kind); det = sp_ > Ls or dp_ > Ld; nmiss += not det
            rt.put(stage='quad_ext_plant', rule=nm, plant=pn, sum_rel=sp_, degree_rel=dp_, line_sum=Ls, line_deg=Ld,
                   largest_weight_share=float(W[k] / W.sum()), verdict='DETECTED' if det else 'MISSED', ok=True)
            print(f'PLANT {nm} {pn}: sum {sp_:.2e} degree {dp_:.2e} {"DETECTED" if det else "MISSED"}', flush=True)
    for nm in dict.fromkeys(r[0] for r in rules):
        (s0, d0), (s1, d1) = floors[(nm, 'h80')], floors[(nm, 'ext')]
        rt.put(stage='floor_change', rule=nm, h80_sum=s0, ext_sum=s1, h80_degree=d0, ext_degree=d1, degree_ratio=float(d0 / max(d1, 1e-300)), ok=True)
    rt.put(stage='summary', plant_misses=nmiss, t_total=round(time.time() - t0, 1), ok=True)
    print(f'QUAD_EXT: plant misses {nmiss}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
