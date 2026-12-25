"""the lift times (1 - w) beside the unchanged one, in the plane.  python lad4.py OUT.jsonl disc|film VALUE"""
import sys, json, numpy as np, lad, lad2, lad3, model as M
old = lad.Scene.lift; DAMP = 0
def lift(s, X, F, body=None, vw=None):
    if not DAMP: return old(s, X, F, body, vw)
    h = s.opt['h']; P = F[0]; inf = np.isinf(P); w = np.where(inf, 0., 1 / (1 + h * np.where(inf, 0., P))); dw = -h * (w * w)[:, None] * np.where(inf[:, None], 0., F[1])
    return old(s, X, (F[0], F[1], F[2] * (1 - w)[:, None], F[3] * (1 - w)[:, None, None] - F[2][:, :, None] * dw[:, None]), body, vw)
lad.Scene.lift = lift
out, job, v = sys.argv[1:4]
for i in (1, 2, 3):
    for DAMP in (0, 1):
        for rs, kw in ([('ref', dict(beta=.5)), ('o0.8', {}), ('o1.6', {}), ('o3.2', {}), ('o0.8', dict(beta=.5)), ('o1.6', dict(beta=.5))] if job == 'disc' else [('q4', {}), ('q8', {}), ('q16', {}), ('q32', {})]):
            r = lad.run('rd' if job == 'disc' else 'dw', float(v), rs, lad2.RP[i], **kw); r['damp'] = DAMP; open(out, 'a').write(json.dumps(r) + '\n'); print({k: r.get(k) for k in ('g', 'rs', 'kw', 'damp', 'leaves', 'error', 'tb')}, np.diag(r['K']).tolist() if 'K' in r else '', flush=True)
