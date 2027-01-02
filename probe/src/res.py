"""res.py SCENES NAME POINT STEP OUT.json LIMIT_SECONDS [state=FILE]: the frozen program's march, stopped between two steps and carried on in another arm. Told bodies only. The frozen files are untouched; what is kept: time, flow, last line, places; matrices are made again as at the start."""
import sys, json, time, io, base64, numpy as np
import scene as sc, form as fo, step as st
f, name, point, dt, out, lim = sys.argv[1:7]; dt = float(dt); lim = float(lim); o = dict(z.split('=') for z in sys.argv[7:]); w0 = time.time(); log = []; say = lambda z: (print(z, flush=True), log.append(z)); pl = lambda v: np.asarray(v).tolist()
s = sc.Scene(f, name, point); F = fo.Form(s.room, s.bodies, s.rho, s.mu, .025, 1., s.mass); m = st.March(F, s, say); R = dict(scene=name, point=point, step=dt, t=[], force=[], push=[], places=[], speeds=[], books=[], log=log, end='running', amounts=F.n)
if 'state' in o:
    J = json.load(open(o['state'])); z = np.load(io.BytesIO(base64.b64decode(J['state']))); R = J['run']; log[:0] = R['log']; R['log'] = log; m.t = float(z['t']); m.q = z['q']; m.x = z['x']; m.line = (z['a'], z['x'], dt); m.top = float(z['top']); m.turn = z['turn'].tolist(); g = m.look(m.q, {}, None, 3); m.M0 = g[1]; m.R0 = m.own(g[2])
    m.rate = ([np.zeros(0), np.zeros(0)], dt); m.slope = None; say('GOES ON from t %.4f' % m.t)
n = int(round(s.T/dt)); i = int(round(m.t/dt)); last = 0
while i < n:
    a = time.time()
    if a-w0+1.1*last > lim: break
    try: h = m.advance(dt)
    except Exception as e: R['end'] = 'STOP/ERROR: '+repr(e); say(R['end']); break
    i += 1; last = time.time()-a; [R[k].append(pl(h[q])) for k, q in (('t', 't'), ('force', 'force'), ('push', 'push'), ('places', 'q'), ('speeds', 'v'))]; R['books'].append({k: pl(v) for k, v in h.items() if k not in ('t', 'force', 'push', 'q', 'v')}); print(h['t'], h['force'].tolist(), '%.0f s' % last, flush=True); json.dump(R, open(out, 'w'))
    b = io.BytesIO(); np.savez_compressed(b, t=m.t, q=m.q, x=m.x, a=m.line[0], top=m.top, turn=np.array(m.turn)); json.dump(dict(state=base64.b64encode(b.getvalue()).decode(), run=R), open(out.replace('.json', '.state'), 'w'))
if i == n: R['end'] = 'done'
json.dump(R, open(out, 'w'))
