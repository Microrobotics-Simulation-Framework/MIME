"""2-D Stokes drag of a disc in a round cavity on a square lattice, with the cut pieces' numbers from a chosen rule.
Space: (lattice biquadratic) x w, w = 1 / (1 + h (1/s_b + 1/s_c)), s the distances to the two walls; lift q V, q = s_c / (s_b + s_c).
Rows a wet cell: test functions 1, x, y of div u; for the space by parts (faces - volume: every function is zero on the walls);
for the lift in two writings: 'parts' = faces + WALL - volume (uses the wall's numbers), 'vol' = volume only.
usage: s2.py pose out.json"""
import sys, json
import numpy as np
from c2 import Ell, panels, rule_panel

H = 1.0
SMOOTH_S = False


class Scene:
    def __init__(self, cb, a=1.0, Rc=3.3):
        self.cb, self.a, self.Rc = np.asarray(cb, float), a, Rc

    def fields(self, X):
        db, dc = X - self.cb, X
        if SMOOTH_S:                                                # wall functions with no singular point: (r^2 - a^2) / 2a
            sb, sc = ((db**2).sum(1) - self.a**2) / (2 * self.a), (self.Rc**2 - (dc**2).sum(1)) / (2 * self.Rc)
            gb, gc = db / self.a, -dc / self.Rc
        else:                                                       # distances: the cavity's centre is a cone point where it lies in the fluid
            rb, rc = np.linalg.norm(db, axis=1), np.linalg.norm(dc, axis=1)
            sb, sc = rb - self.a, self.Rc - rc
            gb, gc = db / rb[:, None], -dc / rc[:, None]
        P, Q = sb * sc, sb * sc + H * (sb + sc)
        gP = gb * sc[:, None] + gc * sb[:, None]
        gQ = gP + H * (gb + gc)
        w, gw = P / Q, (gP * Q[:, None] - P[:, None] * gQ) / (Q**2)[:, None]
        q = sc / (sb + sc)
        gq = (gc * (sb + sc)[:, None] - sc[:, None] * (gb + gc)) / ((sb + sc)**2)[:, None]
        return w, gw, q, gq

    def V(self, X):
        """three motions of the disc: (n, 2, 3), and their gradients d_i V_k (2, 2, 3)."""
        out = np.zeros((len(X), 2, 3))
        out[:, 0, 0] = 1
        out[:, 1, 1] = 1
        out[:, 0, 2], out[:, 1, 2] = -(X[:, 1] - self.cb[1]), X[:, 0] - self.cb[0]
        g = np.zeros((2, 2, 3))
        g[1, 0, 2], g[0, 1, 2] = -1, 1
        return out, g


def q2(xi):
    """biquadratic shape functions on [0,1]^2 and gradients: (n, 9), (n, 9, 2); node (i, j) -> index 3 j + i."""
    def l(t):
        return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], 1)
    lx, dx = l(xi[:, 0])
    ly, dy = l(xi[:, 1])
    N = (ly[:, :, None] * lx[:, None, :]).reshape(len(xi), 9)
    G = np.stack([(ly[:, :, None] * dx[:, None, :]).reshape(len(xi), 9), (dy[:, :, None] * lx[:, None, :]).reshape(len(xi), 9)], 2)
    return N, G


def solve(sc, org, rule, lift='parts', M=5):
    """drag matrix 3 x 3. org: the lattice's origin in (0,1)^2; cells (i, j), -M <= i, j < M."""
    nn = 4 * M + 1
    nid = lambda i, j: (2 * (j + M)) * nn + 2 * (i + M)
    ndof = 2 * nn * nn
    K = np.zeros((ndof, ndof))
    KL = np.zeros((ndof, 3))
    LL = np.zeros((3, 3))
    rows, rl = [], []
    stat = dict(cells=0, pts=0, neg=0)
    for i in range(-M, M):
        for j in range(-M, M):
            x0 = np.array([i, j], float) + org
            corners = x0 + np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
            if (np.linalg.norm(corners, axis=1) > sc.Rc + 1.5).all():
                continue
            body, cav = Ell(sc.cb - x0, sc.a, sc.a), Ell(-x0, sc.Rc, sc.Rc)
            pan, ells = panels([body], cav)
            if not pan:
                continue
            Pv, Wv, FP, FN, WALL = [], [], [], [], []
            for p in pan:
                P, W, BP, BN, he, o = rule_panel(ells, p, **rule)
                Pv.append(P + o), Wv.append(W)
                for c in (0, 1):
                    cid = p[('lo', 'hi')[c]]
                    if cid[0] == 'e':
                        WALL.append((BP[c] + o, BN[c], cid[1] == 0))    # ellipse 0 is the body
                    else:
                        FP.append(BP[c] + o), FN.append(BN[c])
                for q_, xe in ((2, p['xa']), (3, p['xb'])):
                    if xe in (0.0, 1.0):
                        FP.append(BP[q_] + o), FN.append(BN[q_])
            Pv, Wv = np.concatenate(Pv), np.concatenate(Wv)
            stat['cells'] += 1
            stat['pts'] += len(Wv)
            stat['neg'] += int((Wv < 0).sum())
            dof = np.array([nid(i, j) + b * nn + a_ for b in range(3) for a_ in range(3)])
            dof = np.concatenate([2 * dof, 2 * dof + 1])            # x components, then y
            # volume
            N, G = q2(Pv)
            w, gw, q, gq = sc.fields(Pv + x0)
            V, gV = sc.V(Pv + x0)
            u = w[:, None] * N                                      # scalar functions (n, 9)
            gu = gw[:, None, :] * N[:, :, None] + w[:, None, None] * G    # (n, 9, 2)
            # gradient tensors d_i u_k of the 18 vector functions: (n, 18, 2, 2)
            T = np.zeros((len(Wv), 18, 2, 2))
            T[:, :9, :, 0] = gu
            T[:, 9:, :, 1] = gu
            E = 0.5 * (T + T.transpose(0, 1, 3, 2))
            TL = gq[:, :, None, None] * V[:, None, :, :] + q[:, None, None, None] * gV[None]      # (n, i, k, 3)
            EL = 0.5 * (TL + TL.transpose(0, 2, 1, 3))
            K[np.ix_(dof, dof)] += 2 * np.einsum('n,naik,nbik->ab', Wv, E, E)
            KL[dof] += 2 * np.einsum('n,naik,nikm->am', Wv, E, EL)
            LL += 2 * np.einsum('n,nikl,nikm->lm', Wv, EL, EL)
            # rows: phi = 1, x, y about the cell's centre
            ph = lambda X: np.stack([np.ones(len(X)), X[:, 0] - 0.5, X[:, 1] - 0.5], 1)
            gph = np.array([[0, 0], [1.0, 0], [0, 1.0]])
            B = np.zeros((3, 18))
            bl = np.zeros((3, 3))
            uvec = np.zeros((len(Wv), 18, 2))
            uvec[:, :9, 0], uvec[:, 9:, 1] = u, u
            B -= np.einsum('n,pk,nak->pa', Wv, gph, uvec)
            if FP:
                Fp, Fn = np.concatenate(FP), np.concatenate(FN)
                Nf = q2(Fp)[0]
                wf, _, qf, _ = sc.fields(Fp + x0)
                uf = np.zeros((len(Fp), 18))
                uf[:, :9], uf[:, 9:] = (wf[:, None] * Nf) * Fn[:, :1], (wf[:, None] * Nf) * Fn[:, 1:]
                B += ph(Fp).T @ uf
            if lift == 'vol':
                div = np.einsum('ni,nim->nm', gq, V)
                bl += (ph(Pv) * Wv[:, None]).T @ div
            else:
                bl -= np.einsum('n,pk,nkm->pm', Wv * q, gph, V)
                if FP:
                    Vf = sc.V(Fp + x0)[0]
                    bl += ph(Fp).T @ (qf[:, None] * np.einsum('nk,nkm->nm', Fn, Vf))
                for (Wp, Wn, own) in WALL:                             # the lift ON a wall is known: V on its own wall, zero on the others
                    if own:
                        bl += ph(Wp).T @ np.einsum('nk,nkm->nm', Wn, sc.V(Wp + x0)[0])
            for r in range(3):
                row = np.zeros(ndof)
                row[dof] = B[r]
                rows.append(row), rl.append(bl[r])
    act = np.nonzero(np.abs(K).sum(1) > 0)[0]
    K, KL = K[np.ix_(act, act)], KL[act]
    Bm, bL = np.array(rows)[:, act], np.array(rl)
    stat['dep'] = float(np.abs(Bm[0::3].sum(0)).max() / np.abs(Bm[0::3]).max())
    stat['depL'] = float(np.abs(bL[0::3].sum(0)).max())
    sn = np.linalg.norm(Bm, axis=1)
    keep = sn > 0
    Bm, bL = Bm[keep] / sn[keep, None], bL[keep] / sn[keep, None]
    U_, s, Vt = np.linalg.svd(Bm, full_matrices=True)
    r = int((s > 1e-9 * s[0]).sum())
    Up = -Vt[:r].T @ ((U_[:, :r].T @ bL) / s[:r, None])              # least change that meets the rows
    Z = Vt[r:].T
    y = np.linalg.solve(Z.T @ K @ Z, -Z.T @ (K @ Up + KL))
    U = Up + Z @ y
    Rm = LL + KL.T @ U + U.T @ KL + U.T @ K @ U
    stat.update(dof=len(act), rows=int(keep.sum()), rank=r, left=float(np.abs(Bm @ U + bL).max()), least=float(s[r - 1] / s[0]))
    return Rm, stat


RULES = {
    'A4': dict(kind='true', n=4, flat=0), 'A8': dict(kind='true', n=8, flat=0), 'A16': dict(kind='true', n=16, flat=0),
    'B4': dict(kind='true', n=4, flat=2), 'B8': dict(kind='true', n=8, flat=2), 'B16': dict(kind='true', n=16, flat=2),
    'D4': dict(kind='body', n=4, d=4, ns=8, flat=2), 'D8': dict(kind='body', n=8, d=8, ns=16, flat=2), 'D16': dict(kind='body', n=16, d=16, ns=32, flat=2),
    'C4': dict(kind='rootc', n=4, d=4, ns=12, flat=2), 'C8': dict(kind='rootc', n=8, d=8, ns=24, flat=2), 'C16': dict(kind='rootc', n=16, d=16, ns=48, flat=2),
    'N8': dict(kind='node', n=8, d=8, ns=16, flat=2), 'N16': dict(kind='node', n=16, d=16, ns=32, flat=2), 'N32': dict(kind='node', n=32, d=32, ns=64, flat=2),
    'D32': dict(kind='body', n=32, d=32, ns=64, flat=2),
    'REF': dict(kind='true', n=32, flat=2),
}
POSES = {0: ([0.55, 0.3], [0.37, 0.61]), 1: ([1.6, 0.4], [0.13, 0.82]), 2: ([-1.2, 1.45], [0.71, 0.29]), 3: ([0.2, -2.0], [0.5, 0.05]),
         4: ([1.5, 1.45], [0.93, 0.47]), 5: ([-0.4, 0.9], [0.02, 0.33])}

if __name__ == '__main__':
    pose, out = int(sys.argv[1]), sys.argv[2]
    if len(sys.argv) > 4:
        SMOOTH_S = sys.argv[4] == 'smooth'
    names = sys.argv[3].split(',') if len(sys.argv) > 3 else list(RULES)
    cb, org = POSES[pose]
    res = {}
    for name in names:
        for lift in ('parts', 'vol'):
            Rm, st = solve(Scene(cb), np.array(org), RULES[name], lift)
            res[name + ':' + lift] = dict(R=Rm.tolist(), stat=st)
            print(name, lift, np.round(np.diag(Rm), 8), st, flush=True)
    json.dump(dict(pose=pose, cb=cb, org=org, res=res), open(out, 'w'))
