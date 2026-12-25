"""d3.py OUT POSE GAP H L MODE args: derivative of the 6 x 6 drag matrix of a sphere in a spherical shell with respect to the
inner sphere's place, lattice and refined regions held. MODE grad: from one solve and frozen coefficients (complex step).
MODE fd e: central difference of fourth order from four solves. Direction 0: along the centres; 1: a fixed oblique one."""
import json, sys, time, types
import numpy as np
import disc as disc0
import geomc
import loop
from disc import lattice_eval, near_far
from geom import Rig, pose
from levels import leaf_level

src = open(disc0.__file__).read()
for a, b in (('self.B.append(M @ Bw)', '; self.Ms.append(M)'), ('Bl.append(Br @ H3)', '; self.H3s.append(H3)')):
    assert src.count(a) == 1
    src = src.replace(a, a + b)
src = src.replace('self.find_leaves()\n', 'self.find_leaves()\n        self.Ms, self.H3s = [], []\n', 1)
disc = types.ModuleType('disc_kept')
exec(compile(src, 'disc_kept', 'exec'), disc.__dict__)
EPS = 1e-30
OB = np.array([0.36, 0.48, 0.8])


def rig_at(mod, base, shift):
    r = mod.Rig(base.off, base.d, base.ecc, base.h, base.L, base.m)
    assert r.o[-1].tolist() == base.o[-1].tolist()
    r.C0 = base.C0 + shift
    return r


def local(dc, r, il):
    """one leaf's energy matrix over (functions, 6 motions), raw rows and their data, at the complex rig r; polynomials of dc"""
    lf, cf = dc.leaves[il], dc.cell(dc.leaves[il].k, dc.leaves[il].I)
    P, W = r.vol_quad(lf.x0, lf.h)[:2]
    w, gw, qs, gq = r.fields(P)
    v, g = lattice_eval(lf.x0, lf.h, P, True)
    ov, og = cf.own_eval(P, True)
    f = np.concatenate([v[:, cf.sh], ov], 1)
    GR = [w[:, None] * np.concatenate([g[d][:, cf.sh], og[d]], 1) + gw[:, d:d + 1] * f for d in range(3)]
    Vp, gV = r.V(P), r.gradV()
    LG = [[gq[:, d:d + 1] * Vp[:, c] + qs[:, None] * gV[d, c] for c in range(3)] for d in range(3)]
    nl, m = f.shape[1], 3 * f.shape[1]
    A = np.zeros((m + 6, m + 6), complex)
    for i in range(3):
        S = np.zeros((len(P), m + 6), complex)
        S[:, i:m:3], S[:, m:] = GR[i], LG[i][i]
        A += 2 * (S * W[:, None]).T @ S
        j = (i + 1) % 3
        S = np.zeros((len(P), m + 6), complex)
        S[:, j:m:3], S[:, i:m:3], S[:, m:] = GR[i], GR[j], LG[i][j] + LG[j][i]
        A += (S * W[:, None]).T @ S
    Br, gg = np.zeros((4, m), complex), np.zeros((4, 6), complex)
    vf = (w * W) @ f
    for d in range(3):
        Br[d + 1, d::3] -= vf / lf.h
    meets = near_far(lf.x0, lf.h, np.real(r.C0))[0] <= 3.0
    wall = near_far(lf.x0, lf.h, np.real(r.C1))[1] > 7.0
    sh_q = (lambda q: q) if not meets else (lambda q: q - 1)
    both = meets and wall
    if both:
        vq = np.einsum('nct,nc->nt', Vp, gq) * W[:, None]
        xl = (P - lf.x0) / lf.h - lf.md
        for d in range(3):
            gg[d + 1] = (xl[:, d:d + 1] * vq).sum(0)
    else:
        for d in range(3):
            gg[d + 1] = -(Vp[:, d] * (sh_q(qs) * W)[:, None]).sum(0) / lf.h
    ns = len(cf.sh)
    for d in range(3):
        for s in (0, 1):
            y = lf.x0.copy()
            y[d] += s * lf.h
            nb = list(lf.I)
            nb[d] += 2 * s - 1
            sg = 2 * s - 1
            if r.in_region(lf.k, tuple(nb)) and r.refined(lf.k, tuple(nb)):
                sq4 = []
                for a_ in (0, 1):
                    for b_ in (0, 1):
                        z = y.copy()
                        z[(d + 1) % 3] += a_ * lf.h / 2
                        z[(d + 2) % 3] += b_ * lf.h / 2
                        sq4.append((z, lf.h / 2))
            else:
                sq4 = [(y, lf.h)]
            for z, side in sq4:
                (Pf, Wf), (Pb, Wbd) = r.face_quad(z, side, d)
                if len(Wf):
                    ww, _, qf, _ = r.fields(Pf)
                    fv = lattice_eval(lf.x0, lf.h, Pf)[:, cf.sh]
                    Q = np.concatenate([np.ones((len(Pf), 1)), (Pf - lf.x0) / lf.h - lf.md], 1)
                    Br[:, d:3 * ns:3] += sg * (Q * (Wf * ww)[:, None]).T @ fv
                    Vn = r.V(Pf)[:, d]
                    if both:
                        gg[0] += sg * (Wf * qf) @ Vn
                    else:
                        gg += sg * (Q * (Wf * sh_q(qf))[:, None]).T @ Vn
                if both and len(Wbd):
                    gg[0] += sg * Wbd @ r.V(Pb)[:, d]
    return A, Br, gg


def solve(rig):
    dc = disc.Disc(rig)
    dc.assemble()
    l = leaf_level(dc)
    S = loop.Sys(types.SimpleNamespace(lv=[l], dc=dc))
    U, p, info = loop.direct(S, dc.F, dc.G, lambda *a: None)
    DU = l.Dx(U)
    a = dc.F.T @ U
    E = dc.D0 - a - a.T + DU.T @ DU
    return dc, U, p, 0.5 * (E + E.T), info['residual']


def slopes(dc, base, dirs, sols):
    """derivative for several (U, p) at once"""
    out = [[np.zeros((6, 6)) for _ in dirs] for _ in sols]
    for q, u in enumerate(dirs):
        r = rig_at(geomc, base, 1j * EPS * u)
        for i, c in enumerate(dc.cols):
            A, Br, gg = local(dc, r, i)
            m = Br.shape[1]
            for s, (U, p) in enumerate(sols):
                z = np.concatenate([dc.H3s[i] @ U[c], np.eye(6)])
                y = (dc.Ms[i].T @ p[4 * i:4 * i + 4]).T @ (Br.imag / EPS @ z[:m] + gg.imag / EPS)
                out[s][q] += z.T @ (A.imag / EPS) @ z + y + y.T
    return out


if __name__ == '__main__':
    out, po, gap, h, L, mode = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    t0 = time.time()
    off, d = pose(po)
    base = Rig(off, d, 4 - gap, h, L, 3.0)
    dirs = [base.d, OB]
    rec = dict(pose=po, gap=gap, h=h, L=L, mode=mode)
    if mode == 'grad':
        dc, U, p, E, res = solve(rig_at(__import__('geom'), base, 0 * d))
        rec.update(E=E.tolist(), res=res, n=dc.n, leaves=len(dc.leaves), least=min(q.vol / q.h**3 for q in dc.leaves), D=[], D0=[], check=0.0)
        for u in dirs:
            r = rig_at(geomc, base, 1j * EPS * u)
            a, b, e0 = np.zeros((6, 6)), np.zeros((6, 6)), np.zeros((6, 6))
            for i, c in enumerate(dc.cols):
                A, Br, gg = local(dc, r, i)
                z = np.concatenate([dc.H3s[i] @ U[c], np.eye(6)])
                lam = dc.Ms[i].T @ p[4 * i:4 * i + 4]
                m = Br.shape[1]
                a += z.T @ (A.imag / EPS) @ z
                t = lam.T @ (Br.imag / EPS @ z[:m] + gg.imag / EPS)
                b += t + t.T
                e0 += z.T @ A.real @ z
            rec['D'].append((a + b).tolist()), rec['D0'].append(a.tolist())
            rec['check'] = float(np.linalg.norm(e0 - E) / np.linalg.norm(E))
    elif mode == 'loop':                                          # the iterative solve stopped early: value and slope against the direct solve
        from levels import Solver
        dc, U, p, E, res = solve(rig_at(__import__('geom'), base, 0 * d))
        S = loop.Sys(Solver(dc, lambda *a: None))
        ks = [int(v) for v in sys.argv[7].split(',')]
        sols, info = [(U, p)], []
        for k in ks:
            Uk, pk, H = loop.block_cg(S, dc.F, dc.G, limit=k, keep=False)
            sols.append((Uk, pk))
            info.append(dict(k=k, steps=len(H) - 1, whole=H[-1]['whole'], rows=H[-1]['rows'], E=float(np.linalg.norm(H[-1]['E'] + dc.D0 - E) / np.linalg.norm(E))))
        G = slopes(dc, base, dirs, sols)
        for i, g in zip(info, G[1:]):
            i['slope'] = [float(np.linalg.norm(a - b) / np.linalg.norm(b)) for a, b in zip(g, G[0])]
        rec.update(info=info, res=res)
    else:
        e = float(sys.argv[7])
        rec.update(e=e, D=[], D2=[], same=True, res=0.0)
        ref = None
        for u in dirs:
            Es = []
            for v in (1, -1, 2, -2):
                dc, U, p, E, res = solve(rig_at(__import__('geom'), base, v * e * u))
                w = {(q.k, q.I) for q in dc.leaves}
                ref = ref or w
                rec['same'] &= w == ref
                rec['res'] = max(rec['res'], res)
                Es.append(E)
            rec['D'].append(((8 * (Es[0] - Es[1]) - (Es[2] - Es[3])) / 12 / e).tolist())
            rec['D2'].append(((Es[0] - Es[1]) / 2 / e).tolist())
    rec['seconds'] = time.time() - t0
    json.dump(rec, open(out, 'w'))
    print('done', rec['seconds'])
