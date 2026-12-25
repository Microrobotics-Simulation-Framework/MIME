"""yes.py out.jsonl name..: where the check says yes: the least vectors of what it judged, and random ones, read from fields. Is the yes true for the tile, not only for its stored matrices?"""
import sys, json, numpy as np
import cases_s, cases_j, tc


class T(tc.Tiles):
    def sure(s, A, B, C, V, BV, CV):
        ok = super().sure(A, B, C, V, BV, CV)
        if ok:
            n, m = len(A), V.shape[1]; P = np.eye(n) - V @ CV.T; D = s.tau * A - B; M = P.T @ D @ P + CV @ CV.T; w, U = np.linalg.eigh((M + M.T) / 2); r = np.random.default_rng(3); Y = P @ np.hstack([U[:, :6], r.standard_normal((n, 3))]); Y = Y / np.sqrt((Y * (C @ Y)).sum(0)); a, b = s.raw(Y, False); a, b = np.diag(a), np.diag(b); am, bm = (Y * (A @ Y)).sum(0), (Y * (B @ Y)).sum(0)
            s.yes = getattr(s, 'yes', []) + [dict(n=n, m=m, fields=float((s.tau * a - b).min()), matrix=float((s.tau * am - bm).min()), apart=float(np.maximum(abs(a - am), abs(b - bm)).max()))]
        return ok


if __name__ == '__main__':
    np.seterr(all='ignore'); tc.Tiles = T
    for c in sys.argv[2:]:
        try: s = tc.build((cases_j if c[:4] == 'join' else cases_s).scene(c)[0]); o = dict(case=c, said=s.said, why=s.why, yes=s.yes)
        except tc.Refusal as E: o = dict(case=c, stop=str(E))
        open(sys.argv[1], 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); print(c, flush=True)
