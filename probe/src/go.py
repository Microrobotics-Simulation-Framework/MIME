"""go.py NAME:POINT:DT:RULE:LIE[:T] ... : marches one after another, out_*.json each. RULE: new | drawn | today (one part, two passes, as frozen) | one (one part, one pass).
LIE: built; s96, s48 (sides of both discs at the skin); turn (held or first body turned half a side, pi / sides); ring (first ring half as thick); gap (pair: least gap a tenth); stop (told speed 1 until t .52, then nought); stopon (the same at t .55, a step's end)"""
import sys, json, time, numpy as np
import march, form as fm, three as th
def scene(name, point, lie):
    d = json.load(open('open_scenes.json'))[name]; rho = d['rho'][point]; k = dict(n={'s96': 96, 's48': 48}.get(lie), s_n=.025 if lie == 'ring' else None); hard = point == 'HARD'; q0, V = np.array(d['q0'], float), np.array(d['move']['V'], float); ends = None
    B = [fm.room(*d['room'], .125, .6, .25, 1., .5)]+[fm.disc(b['R'], .25, n=(k['n'] or (64 if hard else 32)) if b['R'] >= .2 else None, s_n=k['s_n'] if b['R'] >= .2 else None) if 'R' in b else fm.straight(fm.box(*b['box']), .25) for b in d['bodies']]
    if lie == 'turn': q0[0, 2] += np.pi/(64 if hard else 32)
    if lie == 'gap':                                # the line of body 1 pushed towards body 0 until the least gap is 8e-5
        u = V[1, :2]/np.hypot(*V[1, :2]); r = q0[1, :2]-q0[0, :2]; r = r-(r@u)*u; l = np.hypot(*r); q0[1, :2] += r/l*(1.6+8e-5-l); print('least gap', l-1.6, '->', 8e-5)
    Ts = {'stop': .52, 'stopon': .55}.get(lie); a = lambda t: march.ramp(min(t, Ts) if Ts else t)[0]; w = lambda t: 0. if Ts and t > Ts-1e-12 and not (lie == 'stopon' and t < Ts+1e-9) else march.ramp(t)[1]
    return d, fm.Form(B, d['mu'], rho, 2.5e-6), q0, V, lambda t: (q0+a(t)*V).ravel(), lambda t: (w(t)*V).ravel()
def run(arg):
    name, point, dt, rule, lie = arg.split(':')[:5]; dt = eval(dt); d, F, q0, V, pose, rate = scene(name, point, lie); T = float((arg.split(':')+[0])[5] or d['T']); S = th.Three(F, q0, [True]*len(q0), 1 if rule == 'one' else 2); o = dict(scene=name, point=point, dt=dt, rule=rule, lie=lie, n=F.n, corners=[len(b.G.X) for b in F.b], t=[], F=[], P=[], book=[], alarm=[], sec=[]); f = 'out_'+arg.replace(':', '_').replace('/', '-')+'.json'; print('===', arg, 'unknowns', F.n, o['corners'], flush=True); N = int(round(T/dt))
    for i in range(N):
        t0 = i*dt; w = time.time(); p, r = lambda s: pose(t0+s*dt), lambda s: rate(t0+s*dt)
        if rule in ('new', 'drawn'): e, m, b = S.three(dt, p, r, 'made' if rule == 'new' else 'drawn')
        else: e, b = S.step(dt, p(1.), r(1.), lambda s: (p(s), r(s))); m = e; b = {k: b[k] for k in ('E', 'loss', 'work', 'turn', 'false', 'shut')}
        S.accept(); o['t'].append(t0+dt); o['F'].append(e.ravel().tolist()); o['P'].append(m.ravel().tolist()); o['book'].append(b); o['sec'].append(time.time()-w); print('t %.4f F %s false %.1e turn %.1e shut %.0e %.1fs' % (t0+dt, np.array2string(e.ravel(), precision=4, max_line_width=250), b['false'], b['turn'], b['shut'], o['sec'][-1]), flush=True)
        if i in (0, N//2, N-1): o['alarm'].append(S.alarm()); o.setdefault('alarms', []).append(S.alarms); print('alarm', S.alarms, flush=True)
        json.dump(o, open(f, 'w'), default=float)
if __name__ == '__main__':
    for a in sys.argv[1:]:
        try: run(a)
        except SystemExit as e: print(a, e, flush=True)
