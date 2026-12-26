"""python near.py OUT CASE key=value ... / rule=R / rule=M   the runs of pq3.py again; every accepted step against 32 and 64 small steps of the same rule from the same state"""
from pq3 import *
KEEP = ('y', 'b', 'Q', 'L', 'th', 't', 'P', 'top')
def small(S, p, st, dt, n):
    B = Body(S, dt / n, p['rule'], p['rho'], itmax=200, acc=5); [setattr(B, k, v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()]; B.P = S.zero(); B.Q = 0 * B.Q
    for i in range(n): B.step()
    return B
def go(case, p):
    S, u = start(case, p); dt = p['dt']; B = Body(S, dt, p['rule'], p['rho'], itmax=200, acc=5); B.setvel(u); B.L = 0. if p['nospin'] else B.L; out = []; w = np.repeat(S.w, 2); nr = lambda a: float(np.sqrt(w @ a ** 2)); E0 = sum(B.parts())
    for i in range(int(round(p['T'] / dt))):
        st = {k: (getattr(B, k).copy() if isinstance(getattr(B, k), np.ndarray) else getattr(B, k)) for k in KEEP if hasattr(B, k)}; corr, fz = frozen(B); c = cheap(B, fz); A = corr(0 * B.y)[2]
        _, K0 = S.force(B.y, B.y, fz['parts'], filt=fz['filt']); _, K1 = S.force(B.y, B.y, fz['parts'], filt=fz['filt'], geo=True); E = (.5 * dt * dt * (K1 - K0)).tocsc(); phi = 0 * B.y if abs(E).max() == 0 else A @ spl.eigsh(E, 1, A.tocsc(), which='SA', tol=1e-6)[1][:, 0]
        try: B.step()
        except Exception as ex: out.append(dict(i=i, apart=-c[2], holds=c[3], stop=repr(ex)[:60])); break
        r = dict(i=i, apart=-c[2], holds=c[3], J0=S.jmin(st['y']), J1=S.jmin(B.y), it=B.it, E=[z / E0 for z in B.parts()])
        try: a, b = small(S, p, st, dt, 64), small(S, p, st, dt, 32); m = nr(a.y - st['y']); r.update(err=nr(B.y - a.y) / m, ref=nr(b.y - a.y) / m, J64=S.jmin(a.y), mode=float(phi @ (B.y - a.y)) / (float(phi @ (a.y - st['y'])) or 1.), rate=.5 * S.e ** 2 * float((B.b - a.b) @ (S.M @ (B.b - a.b))) / E0)
        except Exception as ex: r['refstop'] = repr(ex)[:60]
        out.append(r)
        if S.jall(B.y) <= 0: out[-1]['stop'] = 'inside out between points'; break
    return dict(case=case, p=p, rows=out)
if __name__ == '__main__':
    o, case, *a = sys.argv[1:]; gs = ' '.join(a).split('/'); rd = lambda p, s: {**p, **{z.split('=')[0]: (z.split('=')[1] if isinstance(D[z.split('=')[0]], str) else float(z.split('=')[1])) for z in s.split()}}; base = rd(dict(D), gs[0]); res = []
    for g in gs[1:]:
        res.append(go(case, rd(base, g))); json.dump(res, open(o + '.json', 'w'))
        for r in res[-1]['rows']: print(case, g, {k: (float('%.3g' % v) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
