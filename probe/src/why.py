"""why.py out.jsonl name..: where the check in two parts says no: which term does it (diagnosis; the form is not changed)"""
import sys, json, numpy as np
import cases_s, cases_j, tc


class T(tc.Tiles):
    def sure(s, A, B, C, V, BV, CV):
        ok = super().sure(A, B, C, V, BV, CV)
        if not ok and V.shape[1]:
            G = s.raw(V); g = np.linalg.eigvalsh((G + G.T) / 2); GC = V.T @ CV; Gm = GC - V.T @ BV; AV = CV - BV; K = AV - CV @ Gm; d = np.diag(G); P = lambda M: M - CV @ (V.T @ M); n = len(A)
            D = s.tau * A - B; Z = np.eye(n) - V @ CV.T; M0 = Z.T @ D @ Z + CV @ CV.T; w0 = np.linalg.eigvalsh((M0 + M0.T) / 2)[:2]; sc = 1 / np.sqrt(d); w, U = np.linalg.eigh((G * sc).T * sc); Y = K * sc @ U / np.sqrt(np.maximum(w, 1e-300)); q = np.linalg.norm(Y, axis=0)
            s.no = getattr(s, 'no_', []); s.no_ = s.no + [dict(n=n, m=V.shape[1], fields=np.sort(d)[:4].tolist(), matrix=np.sort(np.diag(Gm))[:4].tolist(), least_scaled=w[:3].tolist(), complement=w0.tolist(), coupling=np.sort(q)[-3:].tolist(), K=float(abs(K).max()), at=float(d[np.argmax(np.linalg.norm(K * sc, axis=0))]), Kat=float(np.linalg.norm(K, axis=0)[np.argmax(np.linalg.norm(K * sc, axis=0))]))]
        return ok


if __name__ == '__main__':
    np.seterr(all='ignore'); tc.Tiles = T
    for c in sys.argv[2:]:
        rig = (cases_j if c[:4] == 'join' else cases_s).scene(c)[0]; L = []
        orig = T.tile
        def tile(s, t, old, L=L): L.append(s); orig(s, t, old)
        T.tile = tile
        try: tc.build(rig)
        except tc.Refusal: pass
        T.tile = orig; S = {id(s): s for s in L}.values()
        open(sys.argv[1], 'a').write(json.dumps(dict(case=c, no=[getattr(s, 'no_', []) for s in S]), default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
