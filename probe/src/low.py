"""low.py out.jsonl [planes=..] name..: the directions the check cannot see: energies of the lowest vectors of its matrix, read from matrices and from fields."""
import sys, json, time, resource, numpy as np
import cases_s, cases_t, tc


class T(tc.Tiles):
    def sure(s, A, B, C, V, BV, CV):
        ok = super().sure(A, B, C, V, BV, CV); n = len(A)
        Z = BV - .5 * CV @ (V.T @ BV); H = Z @ CV.T; M = (s.tau + s.ETA) * A - (1 - s.ETA) * B + H + H.T; w, U = np.linalg.eigh(M); wc = np.linalg.eigvalsh(C)
        r = np.random.default_rng(1); k = max(3, int((w < 1e-9).sum())); R = r.standard_normal((n, 3)); R /= np.linalg.norm(R, axis=0); Y = np.hstack([U[:, :min(k, 60)], R]); A1, B1 = s.raw(Y, False); P = CV.T @ Y; Ya = Y - V @ P; _, B2 = s.raw(Ya, False); A0, B0 = Y.T @ A @ Y, Y.T @ B @ Y
        z = 1 / np.sqrt(np.diag(A1 + B1)); q = min(k, 60); Ml = s.tau * A1 - B2; rel = np.linalg.eigvalsh((Ml[:q, :q] * z[:q]).T * z[:q])
        s.o = getattr(s, 'o', []) + [dict(n=n, sel=V.shape[1], ok=ok, low=[int((w < t).sum()) for t in (1e-13, 1e-12, 1e-11, 1e-10, 1e-9)], least=w[:3].tolist(), C=wc[:3].tolist(), cA=np.diag(A0)[:4].tolist(), fA=np.diag(A1)[:4].tolist(), cB=np.diag(B0)[:4].tolist(), fB=np.diag(B1)[:4].tolist(), off=float(max(abs(A0 - A1).max(), abs(B0 - B1).max())), true_least=float(rel[0]), true_most=float((np.diag(B2) / np.diag(A1))[:q].max()))]
        return ok


if __name__ == '__main__':
    np.seterr(all='ignore'); opt = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
    for c in [a for a in sys.argv[2:] if '=' not in a]:
        t0 = time.time(); rig, tp = (cases_t if c[:4] == 'film' else cases_s).scene(c)[:2]; tp = tuple(map(float, opt['planes'].split(','))) if 'planes' in opt else tp
        try: s = T(rig, tp); o = dict(case=c, tiles=s.o, why=s.why, m=s.m, cpiv=s.cpiv)
        except tc.Refusal as E: o = dict(case=c, stop=str(E))
        o['seconds'], o['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        open(sys.argv[1], 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); print(c, round(o['seconds']), o['peak'], flush=True)
