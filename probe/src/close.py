"""close.py CASE: does the boundary of every piece close? The faces' wet parts by the rows' own rule (bx.face_quad), the walls and the volume by the volume rule's own points (core.cell_quad, copied with one addition: it also
gives the strip ends that lie on a wall, with their area vectors). For each piece: |sum of area vectors| / h^2 and |volume by the boundary - volume by the rule| / h^3, at several orders of the rule. Numbers only."""
import sys, json, time, argparse, numpy as np
from numba import njit
import cases3, light
from core import gauss, _uniq, cell_quad
from bx import face_quad

@njit(cache=False)
def cell_quad_w(x0, h, C, R, gx, gw, fx, fw, P, W, N, cnt, mp=0):
    d0 = 0.0
    d1 = 0.0
    n0 = np.empty(3)
    n1 = np.empty(3)
    for i in range(3):
        n0[i] = x0[i] + h / 2 - C[0, i]
        n1[i] = x0[i] + h / 2 - C[1, i]
        d0 += n0[i] ** 2
        d1 += n1[i] ** 2
    d0 = np.sqrt(d0) - R[0]
    d1 = R[1] - np.sqrt(d1)
    hd = h * 0.8660254037844387
    if d0 < -hd or d1 < -hd:
        return 0
    m = 0
    if d0 > hd and d1 > hd:
        for i in range(fx.size):
            for j in range(fx.size):
                for k in range(fx.size):
                    P[m, 0] = x0[0] + h * fx[i]
                    P[m, 1] = x0[1] + h * fx[j]
                    P[m, 2] = x0[2] + h * fx[k]
                    W[m] = h ** 3 * fw[i] * fw[j] * fw[k]
                    m += 1
        return m
    nn = n0 if abs(d0) < abs(d1) else n1
    k = int(np.argmax(np.abs(nn)))
    a = (k + 1) % 3
    b = (k + 2) % 3
    k0 = x0[k]
    k1 = k0 + h
    a0 = x0[a]
    a1 = a0 + h
    b0 = x0[b]
    b1 = b0 + h
    tol = 1e-12
    B = np.empty(60)
    A = np.empty(30)
    Z = np.empty(10)
    nb = 0
    for s in range(2):
        ck, ca, cb, r2 = (C[s, k], C[s, a], C[s, b], R[s] ** 2)
        for kf in (k0, k1):
            q = r2 - (kf - ck) ** 2
            if q > 0 and a0 < ca < a1:
                for g in (-1, 1):
                    B[nb] = cb + g * np.sqrt(q)
                    nb += 1
            for af in (a0, a1):
                q2 = q - (af - ca) ** 2
                if q2 > 0:
                    for g in (-1, 1):
                        B[nb] = cb + g * np.sqrt(q2)
                        nb += 1
        if k0 < ck < k1:
            for af in (a0, a1):
                q = r2 - (af - ca) ** 2
                if q > 0:
                    for g in (-1, 1):
                        B[nb] = cb + g * np.sqrt(q)
                        nb += 1
            if a0 < ca < a1:
                for g in (-1, 1):
                    B[nb] = cb + g * R[s]
                    nb += 1
    j = 0
    for i in range(nb):
        if b0 < B[i] < b1:
            B[j] = B[i]
            j += 1
    nb = _uniq(B, j, b0, b1, tol)
    for ib in range(nb - 1):
        for qb in range(gx.size):
            lb = B[ib + 1] - B[ib]
            bb = B[ib] + lb * gx[qb]
            wb = lb * gw[qb]
            if mp: bb = B[ib] + lb * gx[qb]**2 * (3 - 2 * gx[qb]); wb = lb * gw[qb] * 6 * gx[qb] * (1 - gx[qb])      # added: the face rule's map of a strip's ends, tried in the volume rule
            na = 0
            for s in range(2):
                q0 = R[s] ** 2 - (bb - C[s, b]) ** 2
                for kf in (k0, k1):
                    q = q0 - (kf - C[s, k]) ** 2
                    if q > 0:
                        for g in (-1, 1):
                            A[na] = C[s, a] + g * np.sqrt(q)
                            na += 1
                if k0 < C[s, k] < k1 and q0 > 0:
                    for g in (-1, 1):
                        A[na] = C[s, a] + g * np.sqrt(q0)
                        na += 1
            j = 0
            for i in range(na):
                if a0 < A[i] < a1:
                    A[j] = A[i]
                    j += 1
            na = _uniq(A, j, a0, a1, tol)
            for ia in range(na - 1):
                for qa in range(gx.size):
                    la = A[ia + 1] - A[ia]
                    aa = A[ia] + la * gx[qa]
                    wa = la * gw[qa]
                    if mp: aa = A[ia] + la * gx[qa]**2 * (3 - 2 * gx[qa]); wa = la * gw[qa] * 6 * gx[qa] * (1 - gx[qa])
                    nz = 0
                    for s in range(2):
                        q = R[s] ** 2 - (bb - C[s, b]) ** 2 - (aa - C[s, a]) ** 2
                        if q > 0:
                            for g in (-1, 1):
                                z = C[s, k] + g * np.sqrt(q)
                                if k0 < z < k1:
                                    Z[nz] = z
                                    nz += 1
                    nz = _uniq(Z, nz, k0, k1, 1e-14)
                    for iz in range(nz - 1):
                        zm = (Z[iz] + Z[iz + 1]) / 2
                        lz = Z[iz + 1] - Z[iz]
                        e0 = (bb - C[0, b]) ** 2 + (aa - C[0, a]) ** 2 + (zm - C[0, k]) ** 2
                        e1 = (bb - C[1, b]) ** 2 + (aa - C[1, a]) ** 2 + (zm - C[1, k]) ** 2
                        if e0 < R[0] ** 2 or e1 > R[1] ** 2:
                            continue
                        if m + gx.size > W.size:
                            return -1
                        for en in range(2):                              # added: an end of the strip that is not an end of the cell lies on a wall
                            ze = Z[iz + en]
                            if (en == 0 and iz == 0) or (en == 1 and iz == nz - 2):
                                continue
                            r0 = abs(np.sqrt((bb - C[0, b]) ** 2 + (aa - C[0, a]) ** 2 + (ze - C[0, k]) ** 2) - R[0])
                            r1 = abs(np.sqrt((bb - C[1, b]) ** 2 + (aa - C[1, a]) ** 2 + (ze - C[1, k]) ** 2) - R[1])
                            s = 0 if r0 < r1 else 1
                            c = cnt[0]
                            wk = wb * wa * (1.0 if en == 1 else -1.0)
                            nk = ze - C[s, k]
                            N[c, k] = wk
                            N[c, a] = wk * (aa - C[s, a]) / nk
                            N[c, b] = wk * (bb - C[s, b]) / nk
                            N[c, 3] = abs(nk) / R[s]
                            N[c, 4 + k] = ze
                            N[c, 4 + a] = aa
                            N[c, 4 + b] = bb
                            cnt[0] += 1
                        for qz in range(gx.size):
                            P[m, k] = Z[iz] + lz * gx[qz]
                            P[m, a] = aa
                            P[m, b] = bb
                            W[m] = wb * wa * lz * gw[qz]
                            m += 1
    return m


@njit(cache=False)
def pieces(X, hk, org, C, R, refd, gx, gw, fx, fw, qx, qw, out, face, same, mp):
    P = np.empty((3000000, 3)); W = np.empty(3000000); P2 = np.empty((3000000, 3)); W2 = np.empty(3000000); N = np.empty((400000, 7)); Q = np.empty((400000, 3)); Y = np.empty(400000); cnt = np.zeros(1, np.int64); x0 = np.empty(3)
    for c in range(len(X)):
        h = hk[c]; cnt[0] = 0
        for i in range(3): x0[i] = org[i] + h * X[c, i]
        m = cell_quad_w(x0, h, C, R, gx, gw, fx, fw, P, W, N, cnt, mp); m2 = cell_quad(x0, h, C, R, gx, gw, fx, fw, P2, W2)
        if m != m2: same[0] += 1
        for i in range(min(m, m2)): same[1] = max(same[1], abs(W[i] - W2[i]) + abs(P[i, 0] - P2[i, 0]) + abs(P[i, 1] - P2[i, 1]) + abs(P[i, 2] - P2[i, 2]))
        v = 0.0; a = np.zeros(3); vb = 0.0; ar = 0.0; nmin = 1.0; s0 = 0; s1 = 0
        for i in range(m): v += W[i]
        for i in range(cnt[0]):
            q = 0.0
            for d in range(3): a[d] += N[i, d]; q += N[i, d]**2; vb += N[i, d] * (N[i, 4 + d] - x0[d] - h / 2) / 3
            ar += np.sqrt(q); nmin = min(nmin, N[i, 3])
        for d in range(3):
            for sd in range(2):
                sg = 2. * sd - 1; ns = 2 if refd[c, 2*d + sd] else 1; hh = h / ns; A = 0.0
                for su in range(ns):
                    for sv in range(ns):
                        n = face_quad(d, x0[d] + h * sd, x0[(d + 1) % 3] + hh * su, x0[(d + 2) % 3] + hh * sv, hh, C, R, 0, qx, qw, Q, Y)
                        for i in range(n): A += Y[i]
                a[d] += sg * A; vb += A * h / 6; face[c, 2*d + sd] = A / h**2; ar += A
        out[c, 0] = v / h**3; out[c, 1] = vb / h**3
        for d in range(3): out[c, 2 + d] = a[d] / h**2
        out[c, 5] = ar / h**2; out[c, 6] = nmin; out[c, 7] = cnt[0]

ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--orders', default='4,8;6,12;8,16;12,24;16,32'); A('--map', type=int, default=0); A('--out', default='out/x.json'); a = ap.parse_args(); t0 = time.time(); c = cases3.case(a.case); L = c['L']; res = dict(case=a.case, map=a.map, gap=c['gap'], orders=[])
S = light.Light(3, 7, c['ecc'], c['off'], c['d'], 1., [(c['nest'], 3. / 2**k) for k in range(1, L + 1)], [1.] * (L + 1), 100.); lv = np.array([k for k, x in S.leaf]); X = np.array([x for k, x in S.leaf], np.int64); hk = S.h0 / 2.**lv; nl = len(lv); refd = np.zeros((nl, 6), np.int64); res.update(pieces=nl, t_build=time.time() - t0)
for i in range(nl):
    K = lv[i]
    if K < L:
        for q in range(6): y = X[i].copy(); y[q // 2] += 2 * (q % 2) - 1; p = 2 * y - S.o[K + 1]; refd[i, q] = ((p >= 0) & (p < S.n[K + 1])).all()
fx, fw = gauss(4); al = []; T = 5e-9
for od in a.orders.split(';'):
    ng, nq = map(int, od.split(',')); out = np.zeros((nl, 8)); face = np.zeros((nl, 6)); same = np.zeros(2); pieces(X, hk, S.org, S.C, S.R, refd, *gauss(ng), fx, fw, *gauss(nq), out, face, same, a.map); al.append((out, face))
    e = np.linalg.norm(out[:, 2:5], axis=1); ev = np.abs(out[:, 0] - out[:, 1]); cut = out[:, 7] > 0; o = np.argsort(-e)[:6]; ov = np.argsort(-ev)[:3]; w = face[face > 0]
    pl = []; bins = {}
    for i in range(nl):                                                      # control: a face's wet part left out, every face of every piece; and 1e-8 of a leaf's face taken from every wet face
        for q in range(6):
            if face[i, q] <= 0: continue
            z = out[i, 2:5].copy(); sg = 2 * (q % 2) - 1; z[q // 2] -= sg * face[i, q]; y = out[i, 2:5].copy(); y[q // 2] -= sg * min(1e-8, face[i, q]); b = int(np.floor(np.log10(face[i, q]))); bins.setdefault(max(b, -13), []).append((np.linalg.norm(z) > T, np.linalg.norm(z) > 10 * e.max(), np.linalg.norm(y) > T))
    res['orders'].append(dict(ng=ng, nq=nq, same=(same.tolist() if not a.map else None), cut_pieces=int(cut.sum()), area_worst=float(e.max()), area_median_cut=float(np.median(e[cut])) if cut.any() else None, area_p99_cut=float(np.quantile(e[cut], .99)) if cut.any() else None, area_worst_uncut=float(e[~cut].max()) if (~cut).any() else None, vol_worst=float(ev.max()), vol_median_cut=float(np.median(ev[cut])) if cut.any() else None, over_T=int((e > T).sum()), over_1e6=int((e > 1e-6).sum()), rel_worst=float((e / out[:, 5]).max()), rel_vol_worst=float((ev / out[:, 0]).max()),
        by_level=[float(e[lv == k].max()) for k in range(L + 1)], worst=[dict(leaf=int(i), level=int(lv[i]), err=float(e[i]), vol=float(out[i, 0]), nk_least=float(out[i, 6]), faces=face[i].tolist()) for i in o], worst_vol=[[int(i), float(ev[i]), float(out[i, 0])] for i in ov], control={str(b): [len(v)] + [int(sum(x[j] for x in v)) for j in range(3)] for b, v in sorted(bins.items())}))
    print(a.case, od, 'pieces', nl, 'cut', int(cut.sum()), 'area worst %.1e median %.1e' % (e.max(), np.median(e[cut])), 'vol worst %.1e' % ev.max(), 'over T', int((e > T).sum()), '%.0f s' % (time.time() - t0), flush=True)
v1 = al[-1][0][:, 0]; f1 = al[-1][1]
for r, (o_, f_) in zip(res['orders'], al): r['vol_against_last'] = float(np.abs(o_[:, 0] - v1).max()); r['faces_against_last'] = float(np.abs(f_ - f1).max()); r['rel_vol_against_last'] = float((np.abs(o_[:, 0] - v1) / v1).max())
E0 = np.linalg.norm(al[0][0][:, 2:5], axis=1); i = np.argsort(-E0)[:200]; res['track'] = [[float(E0[j])] + [float(np.linalg.norm(o_[j, 2:5])) for o_, _ in al[1:]] for j in i[:8]]; res['rise'] = [int((np.linalg.norm(q[0][:, 2:5], axis=1) > np.maximum(np.linalg.norm(p[0][:, 2:5], axis=1), 1e-13)).sum()) for p, q in zip(al, al[1:])]
res['wall'] = time.time() - t0; json.dump(res, open(a.out, 'w'), indent=0)
