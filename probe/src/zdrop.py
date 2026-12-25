"""the falling/rising viscous disc of another code (module zvol_vol2d, unchanged), with the energy written two ways:
ledger A: kinetic energy of the new velocity + height BEFORE this step's move (as first written);
ledger B: kinetic energy of the new velocity + height AFTER the move (velocity and height at one time level).
Also the one-number model m (v' - v) = dt (F - c v'), for which ledger A changes by -c v v' dt + m (v' - v)^2 / 2."""
import sys, json, numpy as np, scipy.sparse.linalg as spl, zvol_vol2d as v
CX, R, MU, RHO = 0.513, 0.2, 1.0, 1.0
def drop(n, s=10.0):
    for name, rho_d, g in (('heavy', 10.0, 20.0), ('light', 0.1, 200.0)):
        for sub in (1, 2):
            dt = RHO * R * R / (MU * s) / sub; cy = 0.55 if rho_d > 1 else 0.45; cx = CX; q = None; EA = []; EB = []; Us = []; area = np.pi * R * R
            for k in range(40 * sub):
                m = v.Model(n, cx, cy, R, 'N'); Mass, Visc = m.mats(RHO, rho_d, MU, 100.0)
                l = m.load_disc(lambda x, y: 0 * x, lambda x, y: -(rho_d - RHO) * g + 0 * x)
                if q is None: q = np.zeros(m.N)
                H = (Mass / dt + 2 * Visc).tocsr(); rhs = l + Mass @ q / dt
                Hs, d = v.jac(H); q = d * spl.splu(Hs.tocsc()).solve(d * rhs)
                x, y, w = m.pd; U = m.Ud @ q; N = len(w); Ux = (w @ U[:N]) / area; Uy = (w @ U[N:]) / area
                ke = 0.5 * q @ (Mass @ q); EA.append(ke + (rho_d - RHO) * g * area * cy)
                cx += dt * Ux; cy += dt * Uy; EB.append(ke + (rho_d - RHO) * g * area * cy); Us.append(Uy)
            EA, EB, Us = np.array(EA), np.array(EB), np.array(Us); dA, dB = np.diff(EA), np.diff(EB)
            # one-number model fitted from the first step and the end speed: v1 = vinf (1 - r)
            r = 1 - Us[0] / Us[-1]; a = 1 / r - 1; kk = np.arange(1, len(Us)); vk = 1 - r ** kk; vk1 = 1 - r ** (kk + 1)
            mod = 0.5 * (vk1 - vk) ** 2 - a * vk * vk1                    # ledger A's change in units of m vinf^2
            F = abs((rho_d - RHO) * g * area); meff = F * dt / abs(Us[-1]) / a   # from c vinf = F, a = c dt / m
            print(json.dumps(dict(case='zdrop', n=n, body=name, sub=sub, upsA=int((dA > 0).sum()), upsB=int((dB > 0).sum()),
                  first_up_A=[int(i) for i in np.flatnonzero(dA > 0)[:5]], maxupA_rel=float(max(dA.max(), 0) / abs(EA[0] - EA[-1])),
                  maxupB_rel=float(max(dB.max(), 0) / abs(EB[0] - EB[-1])), dA_first3=dA[:3].tolist(), dB_first3=dB[:3].tolist(),
                  model_r=float(r), model_a=float(a), model_ups=int((mod > 0).sum()), model_dA_first3=(meff * Us[-1] ** 2 * mod[:3]).tolist())), flush=True)
if __name__ == '__main__': drop(int(sys.argv[1]))
