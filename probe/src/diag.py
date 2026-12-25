"""diag.py out.jsonl [planes=a,b] name..: the frozen form's set-up at drawn scenes: rank of the flows through each tile face, place of the refusal, where the arithmetic goes, least value of each tile's check."""
import sys, json, time, resource, numpy as np
import cases_s, tc5 as tc, plan


class T(tc.Tiles):
    def faces(s):
        super().faces(); s.lack = []
        P = plan.three(s.tp)
        for k, q in s.K.items():
            if not q['m']: continue
            e = np.linalg.svd(q['q'], compute_uv=False); a, b = np.array(s.txy[k[0]]), np.array(s.txy[k[1]]); n = int((e > 1e-10 * e[0]).sum())
            s.lack.append(dict(tiles=list(k), at=[a.tolist(), b.tolist()], parts=q['m'], functions=len(q['f']), rank=n, least=float(e[min(q['m'], len(e)) - 1] / e[0]), next=float(e[n - 1] / e[0])))

    def sure(s, A, B, C, V, BV, CV):
        ok = super().sure(A, B, C, V, BV, CV)
        Z = BV - .5 * CV @ (V.T @ BV); H = Z @ CV.T; M = (s.tau + s.ETA) * A - (1 - s.ETA) * B + H + H.T
        d = np.diag(M); w = np.linalg.eigvalsh(M); u = np.linalg.eigvalsh((M / np.sqrt(d)).T / np.sqrt(d)) if (d > 0).all() else [np.nan]
        s.chk = getattr(s, 'chk', []) + [dict(n=len(A), sel=V.shape[1], ok=ok, least=float(w[0]), scaled=float(u[0]), dmin=float(d.min()), Amin=float(np.diag(A).min()))]
        return ok


def one(name, opt):
    rig, tp, words = cases_s.scene(name)[:3]
    if 'planes' in opt: tp = tuple(float(v) for v in opt['planes'].split(','))
    o = dict(case=name, words=words, planes=tp, hits=plan.hits(rig, tp)); T.tp = tp; box = []
    old = T.faces
    def keep(s): box.append(s); old(s)
    T.faces = keep
    try: s = T(rig, tp); o['out'] = 'built'; o.update(m=s.m, nfix=s.nfix, cpiv=s.cpiv, k0=s.k0)
    except tc.Refusal as E: o['out'] = str(E); s = box[0]
    finally: T.faces = old
    n = s.n; o.update(n=n, faces=len(s.lack), lack=[l for l in s.lack if l['least'] < 1e-6], least_other=min([l['least'] for l in s.lack if l['least'] >= 1e-6] or [0]), work={k: round(v / n / 3300, 2) for k, v in tc.FL.items()}, checks=getattr(s, 'chk', []), tiles=s.info, why=s.why, t={k: round(v, 1) for k, v in s.t.items()}, co=[len(c) for c in s.co])
    return o


if __name__ == '__main__':
    np.seterr(all='ignore'); opt = dict(a.split('=') for a in sys.argv[2:] if '=' in a); cases_s.SEED = int(opt.get('seed', cases_s.SEED))
    for c in [a for a in sys.argv[2:] if '=' not in a]:
        t0 = time.time(); o = one(c, opt); o['seconds'], o['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        open(sys.argv[1], 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); print(c, o['out'], round(o['seconds']), o['peak'], flush=True)
