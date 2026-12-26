"""Where the slowest vectors live once the gradient copies are solved whole: share of the weight near corners, bodies, elsewhere."""
import numpy as np, sys, json
import nx, gr
def run(kind, n, gap, st='full'):
    g = nx.Geo(kind, n, gap); S, R, (K, XX), M, b, one, Tg = nx.build(g, 0, [st], 2, 3, 8, 1, LV=gr.LV[:1])
    Ra = R[st]; keys = list(S[st].ix); M0, _ = nx.precond(Ra, keys, g, '2'); cx = gr.Ctx(Ra, Tg[st], {})
    L = np.linalg.qr(Ra, 'r'); sc = np.linalg.norm(Ra, axis=0); out = {}
    for name, C in (('base', 0), ('E0', gr.joint(cx, [0])[0])):
        e, U = np.linalg.eigh(L @ (M0 + C) @ L.T); i0 = np.nonzero(e > 1e-9 * e[-1])[0][0]; res = []
        for j in range(i0, i0 + 8):
            v = np.linalg.lstsq(L, U[:, j], rcond=1e-10)[0] * sc; w = {}
            Tq = Ra @ Tg[st]['lv'][0][0]; Q = np.linalg.qr(Tq)[0]; inT = float(((Q.T @ U[:, j]) ** 2).sum())  # share of its flow that the copies can make
            for kk, val in zip(keys, v):
                if kk[0][0] == 'p': reg = 'filmscalar'
                else:
                    x, y = kk[1][0] - g.o, kk[1][1] - g.o; dw = min(x, y, n - x, n - y) if kind == 'two' else n / 2 - np.hypot(x - n / 2, y - n / 2)
                    db = min(np.hypot(x - bx, y - by) - br for bx, by, br in g.bod)
                    cor = kind == 'two' and max(min(x, n - x), min(y, n - y)) < .15 * n
                    reg = 'corner' if cor else 'body' if db < 1.5 else 'wall' if dw < 1.5 else 'open'
                w[reg] = w.get(reg, 0) + val * val
            tot = sum(w.values()); res.append(dict(value=float(e[j]), flow_in_copies=round(inT, 3), **{k_: round(v_ / tot, 3) for k_, v_ in w.items()}))
        out[name] = res
    return dict(kind=kind, n=n, set=st, slow=out)
if __name__ == '__main__':
    a = dict(s.split('=') for s in sys.argv[1:]); r = run(a['kind'], int(a['n']), float(a.get('gap', .05)), a.get('set', 'full'))
    print(json.dumps(r)); open(a.get('out', 'diag.jsonl'), 'a').write(json.dumps(r) + '\n')
