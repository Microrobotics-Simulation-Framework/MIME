"""driver: python run.py TAG KIND N1 N2 LOAD C [C ...]   (C negative: the nearly whole side; 'sanity' as TAG prefix adds checks)"""
import sys, json, os
import numpy as np
import bc


def sanity(m):
    N = m.N
    S = len(m.comps)
    tot = N.zeros((2, S))
    mx = N(0)
    worst = N(0)
    for cell in m.cells:
        acc = N.zeros((2, S))
        for (ek, nrm) in m.cell_edges(*cell):
            if (cell, ek) in m.FT:
                ft, nrm = m.FT[(cell, ek)]
                a = 0 if nrm[0] != 0 else 1
                acc[a] += nrm[a] * ft[0]
        tot += acc
        dvx, dvy = m.dv[cell]
        for key, k in m.ids.items():
            if key[0] == 'O':
                continue
            for a, dv in ((0, dvx), (1, dvy)):
                if a not in m.comps[k]:
                    continue
                sc = max(abs(acc[a, k]), abs(dv[k]))
                if sc > mx:
                    mx = sc
                if sc > 0:
                    e = abs(acc[a, k] - dv[k]) / sc
                    # judge on the piece's own scale: skip entries far below the piece's largest
                    worst = max(worst, abs(acc[a, k] - dv[k]))
    out = dict(sum_rows=str(max(abs(v) for v in tot.ravel())), flux_vs_div_abs=str(worst), largest_entry=str(mx))
    if m.small:
        T = m.T
        out['areaT_rel'] = str(abs(m.area[T] * 2 * m.n1 * m.n2 / (m.c * m.c) - 1))
        dvx, dvy = m.dv[T]
        acc = N.zeros((2, S))
        for (ek, nrm) in m.cell_edges(*T):
            if (T, ek) in m.FT:
                ft, nrm = m.FT[(T, ek)]
                a = 0 if nrm[0] != 0 else 1
                acc[a] += nrm[a] * ft[0]
        w = N(0); sc = N(0)
        for key, k in m.ids.items():
            if key[0] == 'O':
                continue
            for a, dv in ((0, dvx), (1, dvy)):
                if a in m.comps[k]:
                    w = max(w, abs(acc[a, k] - dv[k])); sc = max(sc, abs(dv[k]))
        out['T_flux_vs_div_rel'] = str(w / sc)
    return out


def main():
    tag, kind, n1, n2, load = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    os.makedirs('out', exist_ok=True)
    with open('out/%s.jsonl' % tag, 'w') as f:
        for cstr in sys.argv[6:]:
            neg = cstr.startswith('-')
            m = bc.Model(kind, cstr, (n1, n2), load, whole_extra=neg)
            base = dict(kind=kind, c=cstr, n=[n1, n2], load=load)
            if tag.startswith('sanity'):
                r = m.solve([(e, 'c') for e in m.wet_edges()], check=True)
                d = dict(base, arm='sanity', rowres=str(r['rowres']), sym=str(r['sym']), **sanity(m))
                f.write(json.dumps(d) + '\n'); f.flush()
            A = bc.arms_neg(m) if neg else bc.arms_pos(m)
            for name, r in A.items():
                f.write(json.dumps(dict(base, arm=name, nd=r['nd'], nr=r['nr'], E=str(r['E']))) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
