"""One pose, one level count: cycles on H = K + r B'B (condition by 40 CG steps, random stress load), then the saddle solve by MINRES with the true residual.
Arrangement 'lev': a weight per level, new nodes only; cycles: level-wise patches (control), and the change of basis of dev.py (psi, also on the region's surface).
Arrangement 'one': one weight, all nodes inside each region; cycles: level-wise patches (control), and psi for the old nodes on the region's surface
(--dev face: with one more patch a coarse face of each region's surface, dev.face_patches).
python arm.py --pose P --lev L --out out/x.json"""
import numpy as np, time, json, argparse, resource, fc, dev, refs, poses
from solve import cg
def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A('--pose', type=int, default=3); A('--lev', type=int, default=1); A('--m', type=float, default=2); A('--h', type=float, default=2); A('--ecc', type=float, default=3.9); A('--r', type=float, default=100)
    A('--maxit', type=int, default=300); A('--arr', default='lev,one'); A('--dev', default='psi'); A('--faces', type=int, default=1); A('--out', default='out/x.json')
    a = ap.parse_args(); res = dict(vars(a)); t0 = time.time()
    def save(): res['wall'] = time.time() - t0; res['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'), indent=0)
    O, Dd = poses.poses(); off, d = O[a.pose], Dd[a.pose]; gap = 4 - a.ecc; mid = off + (a.ecc + 3 + gap / 2) * d; reg = [(mid, a.m * a.h / 2**k) for k in range(1, a.lev + 1)]; F0 = refs.drag(3, 7, a.ecc)
    for arr in a.arr.split(','):
        if arr == 'lev': res['levels'] = a.lev
        lk = [a.h / 2**k for k in range(a.lev + 1)] if arr == 'lev' else [a.h] * (a.lev + 1); q0 = res[arr] = {}
        S = fc.Rig(3, 7, a.ecc, off, d, a.h, reg, lk, a.r, 0 if arr == 'lev' else 1); q0.update(ndof=S.ndof, nu=S.nu, nleaf=S.nleaf, n=S.n, t_asm=S.t_asm, piece_min=float(S.piv[:, 0].min())); save()
        rng = poses.load_rng(a.pose); nk = S.Dh.shape[0] - S.nrow; xi = np.zeros(S.Dh.shape[0]); xi[:nk] = rng.standard_normal(nk); br = S.Dht @ xi; rhs = S.rhs(); rnd = [br, np.zeros(S.nrow)]; S.metric()
        for nm in ('control', 'psi'):
            q = q0[nm] = {}; t = time.time()
            if nm == 'control': S.setup('cell+star'); cyc = S.cycle
            elif a.dev == 'direct':
                S2 = fc.Rig(3, 7, a.ecc, off, d, a.h, reg, lk, a.r, 1, bnd=1); Gn = dev.Gen2(S, S2, 'cell+star', a.faces); del S2; cyc = Gn.cycle; q.update(psi=[int(v) for v in Gn.added], left_out=Gn.nzero, check=Gn.check, noise=Gn.noise)
            else:
                Gn = dev.Gen(S, 'cell+star', 0, 1, closed=1) if arr == 'lev' else dev.Gen(S, 'cell+star', 0, 0, closed=2, guard=1e-24 if a.dev == 'psi' else 0, struct=a.dev != 'psi', extra_fn=dev.face_patches if a.dev != 'psi' else None); cyc = Gn.cycle; q.update(psi=[int(v) for v in Gn.added], left_out=Gn.nzero)
            q.update(t_setup=time.time() - t, npatch=S.npatch, pivot=float(S.pmin[0]))
            try: x, it, kap, hist = cg(S.H, cyc, br, maxit=40); q['cg'] = dict(it=it, kappa=float(kap), last=float(hist[-1]), true=float(np.linalg.norm(br - S.H(x)) / np.linalg.norm(br)))
            except Exception as e: q['cg'] = 'failed: ' + type(e).__name__
            print(arr, nm, q, flush=True); save()
            if nm == 'control': continue
            for tag, b in (('load', rhs), ('rnd', rnd)):
                if arr == 'lev' and tag == 'rnd': continue
                t = time.time()
                try:
                    x, it, hist, tr = S.saddle(cyc, b, a.maxit); z = dict(it=it, last=float(hist[-1]), trueres=tr, t=time.time() - t)
                    if tag == 'load': F = S.drag(x[0]); z.update(F=F, err_pct=100 * (F / F0 - 1))
                except Exception as e: z = 'failed: ' + type(e).__name__
                q['sad_' + tag] = z; print(arr, nm, tag, z, flush=True); save()
    print('done', res['wall'], res['peak_gib'])
if __name__ == '__main__': main()
