"""shear-dependent fluid: both energies with the true law, any balanced stress; and the force from energies at two loads"""
import sys, copy, numpy as np, mscene as ms, mref, encl, wscn
def strain(e, j):
    n = 4; I = e.pI; L = e.L; d1 = np.stack([i*L[:, 1]**max(i-1, 0)*L[:, 2]**k for i, k in I], 1)@e.pC; d2 = np.stack([k*L[:, 1]**i*L[:, 2]**max(k-1, 0) for i, k in I], 1)@e.pC; g = np.einsum('dqa,tdx->tqax', np.stack([d1, d2]), e.Ji); u = e.U[:, j].reshape(2, -1)[:, e.D]; h = np.einsum('dta,tqax->tqdx', u, g); return 2*h[..., 0, 0]**2+2*h[..., 1, 1]**2+(h[..., 0, 1]+h[..., 1, 0])**2
def law(m): n, g = m['n'], m['g0']; return (lambda G: m['mu']*(1+G/g**2)**((n-1)/2)), (lambda G: m['mu']*g*g/(n+1)*((1+G/g**2)**((n+1)/2)-1))
def star(m, S):
    """conjugate of the energy, S = |dev stress|^2: solve 2 mu(G)^2 G = S"""
    mu, w = law(m); lo, hi = np.zeros_like(S), np.full_like(S, 1.)
    for _ in range(80): b = 2*mu(hi)**2*hi < S; hi = np.where(b, 4*hi, hi)
    for _ in range(90): c = (lo+hi)/2; b = 2*mu(c)**2*c < S; lo = np.where(b, c, lo); hi = np.where(b, hi, c)
    G = (lo+hi)/2; return np.sqrt(np.maximum(S*G/2, 0))-w(G)
def both(sc, j, amp, q, its=25):
    sc = copy.deepcopy(sc); l = sc['loads'][j]; sc['loads'] = [dict(l, f0=[amp*x for x in l['f0']], A=(amp*np.array(l['A'])).tolist()) if 'side' not in l else dict(l, p=amp*l['p'])]; fl = sc['fluid']; mesh = mref.mesh(sc, q); fac = None; mu, w = law(fl); last = None
    for it in range(its):
        e = encl.Enc(sc, q, mesh=mesh, factor=fac, nq=7); e.above(); G = strain(e, 0); f = e.tag == 0; work = float(e.Fv[:, 0]@e.U[:, 0]) if e.press else float((e.wq*np.einsum('tqd,tqd->tq', e.fq[..., 0], vel(e))).sum())
        d = 1 if last is None else abs(work/last-1); last = work
        if d < 1e-7: break
        fac = np.ones_like(e.wq); fac[f] = mu(G[f])/fl['mu']
    s = e.soft; W = e.wq; den = np.where(f[:, None], w(G), e.mu[:, None]*G/2); load = work
    Up = float((W*den)[s].sum())-load; e.below(); sg = e.sig[..., 0]; S = (sg[..., 0]-sg[..., 1])**2/2+2*sg[..., 2]**2; ph = np.where(f[:, None], star(fl, S), S/4/e.mu[:, None]); Lo = -float((W*ph)[s].sum()); return Up, Lo, load, it, e.nt
def vel(e):
    N = np.stack([e.L[:, 1]**i*e.L[:, 2]**k for i, k in e.pI], 1)@e.pC; return np.einsum('dta,qa->tqd', e.U[:, 0].reshape(2, -1)[:, e.D], N)
if __name__ == '__main__':
    O = ms.openset(); dl = .05
    for nm, j, q in [(a, int(b), float(c)) for a, b, c in (x.split(':') for x in sys.argv[1:])] or [('Q2_disc_wall', 0, 1.5), ('Q3_soft_wall', 0, 2.), ('Q3_soft_wall', 1, 2.)]:
        u, l, P, it, nt = both(O[nm], j, 1., q); u1, l1, *_ = both(O[nm], j, 1+dl, q); u0, l0, *_ = both(O[nm], j, 1-dl, q); hi, lo = (-l1+u)/dl, (-u+l0)/dl
        print(nm, j, 'rounds', it, 'pieces', nt, 'energy', u, l, 'gap %.2e' % ((u-l)/abs(u)), 'work %.6g' % P, 'work/(-energy) %.3f' % (P/-u), 'work from energies [%.4f, %.4f] of the answer' % (lo/P, hi/P), flush=True)
