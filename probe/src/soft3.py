"""soft3.py OUT th=.875 mm=2 + drv.py's words: a soft body's step of several solves: middle parts (plain solve over half the part, then twice the solved less the old for speeds, places and stretch), then a backward part. th=0: drv.py's own step."""
import sys, json, time, numpy as np, rm, drv, scn
def part(m, h, mid, reb, again):
    t = m.t; m.dt = h/2 if mid else h
    for z in range(again): m.step(commit=False, force_rebuild=bool(z == 0 and reb))
    r = m.step(force_rebuild=bool(again == 0 and reb)); drv.water_side(m, r)
    if mid: v = m.M.bv[0]; m.a = 2*m.a-m.ao; m.F1 = 2*m.F1-m.F0; m.Y = 2*m.Y-m.Yo; m.uv = 2*m.uv-m.uo; m.M.X = m.M.X+m.M.glide([m.Y]); m.t = t+h
    return r
def main(out, kw):
    k = dict(kw); S, G, rho = drv.scene(k); room0 = scn.rect(8, 6); g = lambda z, d: float(k.pop(z, d)); dt = eval(str(k.pop('dt'))); T, o, f, tw, th, mm, again = g('T', S.pop('T')), int(g('order', 1)), g('f', 1), int(g('twin', 0)), g('th', .875), int(g('mm', 2)), int(g('again', 1)); geo = {z[2:]: float(k.pop(z)) for z in list(k) if z.startswith('g_')}; assert not k, k
    m = drv.Drv(room=S.pop('room', room0), G=G, rho=rho, dt=dt, order=o, f=f, geo=geo, **S); m.S['mu'] = 1.; rows = []; t0 = time.time(); nm = mm if th else 0
    for i in range(int(round(T/dt))):
        reb = bool(tw and i and i % tw == 0); E0 = m.E(m.a)+m.W(m.F1); W = 0.; push = 0.; Q = []
        for j in range(nm): h = th*dt/nm; r = part(m, h, True, reb and j == 0, again); W += 2*r['work']; push = push+h*np.array(r['P']); Q.append((r['t'], r['P']))
        h = (1-th)*dt if nm else dt; r = part(m, h, False, reb and not nm, again); W += r['work']; push = push+h*np.array(r['P']); E1 = m.E(m.a)+m.W(m.F1); m.t = (i+1)*dt
        rows.append(dict(t=m.t, P=r['P'], push=(push/dt).tolist(), parts=Q, V=r['Vm'], c=r['c'], E=m.E(m.a), W=m.W(m.F1), rise=E1-E0-W, work=W, ho=r['ho']['dE'] if r['ho'] else 0., det=r['det']))
        if i < 3 or i % 5 == 4: print(out, i+1, '%.4f' % m.t, 'P', np.round(r['P'], 3).tolist(), 'E %.4f W %.4f rise %.2e work %.2e det %.3f %.3f %.0fs' % (rows[-1]['E'], rows[-1]['W'], rows[-1]['rise'], W, *r['det'], time.time()-t0), flush=True); json.dump(rows, open(out, 'w'))
        assert np.isfinite(E1)
    json.dump(rows, open(out, 'w')); print(out, 'DONE', len(rows), '%.0f' % (time.time()-t0), flush=True)
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))
