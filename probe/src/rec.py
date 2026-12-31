"""rec.py: how every form of round 9 is read (numpy only). One Rec per run; the same row for seats and scorers.
  r = Rec('C', 'sweep-box-x', 'FLAGSHIP', cell=1., dt=.05)
  r.add(q, F, unknowns=812, per_point=36, points=90000, iters=None)                          # SWEEP, PAIR, CORNER, STRAND: q = place, F = the forces read (vector)
  r.add(t, F, energy=E, work=W, spent=D, unknowns=...)                                        # marches: after EVERY step. E: energy now (moving + stored, water and soft bodies; a told body has none),
                                                                                              # W: work of the driver in this step = dt x force . speed, both at the step's end; D: rubbed away by viscosity in this step. NOT the form's own losses.
                                                                                              # handed=H (please give it): energy of the old flow (and strain) as this step gets it, after the hand-over, before the solve. Without it a small false gain hides behind the step's own loss
  r.start(E0)                                                                                 # marches: energy at t = 0 (RELEASE: the stored energy)
  r.gradient(f, q, own=g)                                                                     # f(q) -> F; own: the form's own dF/dq if it has one
  r.zoom(f)                                                                                   # after add(...) at all places of a sweep: is its largest step a jump or a slope?
  row = r.row(truth)                                                                          # truth = (q, F) arrays or None; append(row, 'rows.jsonl'); print(table([row, ...])); trend([rows of steps or cells])
F in % is always |error| / |F| with F the vector you read; read the holding force where there is one, else the push of ONE motion at a time (one Rec each). A count with a new name is simply another keyword."""
import json, numpy as np
FORCE, TOLD, JUMP, FALSE, SLOPE, OWN = 1., 5., 1., .2, 1., .01                                # the lines, %
SHRINK = .6                                                                                   # half cells: at most this times the jump and the error
class Rec:
    def __init__(s, form, test, point, cell=1., dt=.05, **k): s.head = dict(form=form, test=test, point=point, cell=cell, dt=dt, **k); s.q, s.F, s.E, s.C, s.H, s.E0, s.g, s.z = [], [], [], [], [], 0., None, None
    def start(s, E0): s.E0 = float(E0)
    def add(s, q, F, energy=None, work=0., spent=0., handed=None, **counts): s.q.append(float(q)); s.F.append(np.atleast_1d(np.asarray(F, float))); s.E.append((energy, work, spent)); s.H.append(handed); s.C.append(counts)
    def jump(s):                                   # step between neighbours less the mean of the steps beside it: J for a jump J, third order small for a smooth curve. -> worst %, its place
        F = np.array(s.F); d = np.diff(F, axis=0)
        if len(d) < 3: return None, None
        e = np.linalg.norm(d[1:-1]-(d[:-2]+d[2:])/2, axis=1)/s.size(); i = int(e.argmax()); return 100*float(e[i]), i+1
    def size(s): return float(np.median(np.linalg.norm(np.array(s.F), axis=1)))
    def spread(s, deg=4): F = np.array(s.F); q = np.array(s.q); x = 2*(q-q.min())/np.ptp(q)-1; k = min(deg, len(q)-2); return 100*float(np.linalg.norm(F-np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyfit(x, F, k)).T, axis=1).max())/s.size()     # farthest from a smooth curve of degree 4
    def zoom(s, f, last=1e-4):                     # halve the interval of the largest step, keeping the half that changes more
        _, i = s.jump(); a, b = s.q[i], s.q[i+1]; A, B = s.F[i], s.F[i+1]; w0 = b-a; h = [(b-a, 100*float(np.linalg.norm(B-A))/s.size())]
        while b-a > last*w0: m = (a+b)/2; M = np.atleast_1d(np.asarray(f(m), float)); a, b, A, B = (a, m, A, M) if np.linalg.norm(M-A) > np.linalg.norm(B-M) else (m, b, M, B); h.append((b-a, 100*float(np.linalg.norm(B-A))/s.size()))
        s.z = dict(at=(a+b)/2, left_pct=h[-1][1], first_pct=h[0][1], width=b-a, is_jump=bool(h[-1][1] > max(1e-6, 10*h[0][1]*(b-a)/w0)), hist=h); return s.z
    def gradient(s, f, q, own=None, steps=(1e-1, 1e-2, 1e-3, 1e-4, 1e-5)):
        """careful differences: (f(q+e) - f(q-e)) / 2e on a ladder of e. noise: f(q) twice. A step where noise could move the slope by over half the line is not used."""
        F0, F1 = [np.atleast_1d(np.asarray(f(q), float)) for _ in (0, 1)]; n = np.linalg.norm; noise = max(float(n(F1-F0)), 4e-16*float(n(F0))); D = np.array([(np.atleast_1d(f(q+e))-np.atleast_1d(f(q-e)))/(2*e) for e in steps]); flat = .01*float(n(F0)); d = [float(n(a-b)) for a, b in zip(D[1:], D[:-1])]; j = int(np.argmin(d)); best = D[j+1]; G = max(float(n(best)), flat)     # flat: a slope under 1 % of F a cell is read on that scale
        use = [k for k, e in enumerate(steps) if e <= 1.01e-2 and noise/e < .005*G]; off = [100*float(n(D[k]-best))/G for k in use]; s.g = dict(q=float(q), steps=list(steps), slopes=D.tolist(), noise=noise, used=len(use), apart_pct=max(off) if off else None, one_slope=bool(len(use) >= 2 and max(off) <= SLOPE), has_own=own is not None)
        if own is not None: s.g['own_pct'] = 100*float(n(np.atleast_1d(own)-best))/G; s.g['ladder_pct'] = 100*min(d)/G      # own can't be judged finer than the ladder's own agreement
        return s.g
    def energy(s):
        """lost_i = work - spent - rise of energy: what the form (its step rule, its hand-over) took away. Under 0: FALSE energy. With `handed` two finer readings: gain = handed - energy before (over 0: false), and step = work - spent - (energy - handed) (under 0: false). All in % of the turnover (work + spent, absolute), a step against the mean turnover of a step"""
        if s.E[0][0] is None: return None
        E = np.array([[float(v) for v in e] for e in s.E]); rise = np.diff(np.r_[s.E0, E[:, 0]]); lost = E[:, 1]-E[:, 2]-rise; tot = max(np.abs(E[:, 1:]).sum(), 1e-300); m = tot/len(E); bad = np.maximum(-lost, 0); two = all(h is not None for h in s.H)
        if two: gain = np.array(s.H, float)-np.r_[s.E0, E[:-1, 0]]; bad = np.maximum(gain, 0)+np.maximum(-lost-gain, 0)
        return dict(hides=not two, false_worst=100*bad.max()/m, false_step=int(bad.argmax())+1, false_sum=100*bad.sum()/tot, lost_sum=100*lost.sum()/tot, rises=int((rise > 1e-9*m).sum()), lost=(100*lost/m).tolist())
    def row(s, truth=None, tail=.5):
        """truth (q, F): sweeps by a curve of degree 4 at most through its places, marches by straight lines; marches are read on the last half of the steps, worst and mean"""
        F = np.array(s.F); r = dict(s.head, n=len(F), F=float('%.6g' % s.size())); m = s.E[0][0] is not None; q = np.array(s.q)
        if truth is not None:
            tq, tF = np.asarray(truth[0], float), np.asarray(truth[1], float).reshape(len(truth[0]), -1)
            if m: T = np.stack([np.interp(q, tq, c) for c in tF.T], 1)
            elif all(np.isclose(tq, v).any() for v in q): T = np.array([tF[np.isclose(tq, v).argmax()] for v in q])
            else: c = tq.mean(); T = np.polynomial.polynomial.polyval(q-c, np.polynomial.polynomial.polyfit(tq-c, tF, min(4, len(tq)-1))).T.reshape(len(q), -1)
            e = 100*np.linalg.norm(F-T, axis=1)/np.maximum(np.linalg.norm(T, axis=1), 1e-300); k = q > q.max()*(1-tail) if m else np.ones(len(q), bool); r.update(err_worst=float(e[k].max()), err_mean=float(np.linalg.norm((F-T)[k].mean(0))/np.linalg.norm(T[k].mean(0))*100), force='pass' if e[k].max() <= FORCE else '5 %' if e[k].max() <= TOLD else 'MISS')
        if not m: r['jump_pct'], i = s.jump(); r['spread_pct'] = s.spread() if len(F) > 6 else None; r['jump'] = None if i is None else 'pass' if r['jump_pct'] <= JUMP else 'MISS'
        if s.z: r.update(zoom_left_pct=s.z['left_pct'], is_jump=s.z['is_jump'], jump='pass' if not s.z['is_jump'] or s.z['left_pct'] <= JUMP else 'MISS')      # what the zoom leaves decides: a steep slope isn't a jump
        elif r.get('jump') == 'MISS': r['jump'] = 'zoom needed'
        w = s.energy()
        if w: r.update({k: v for k, v in w.items() if k != 'lost'}, energy='pass' if max(w['false_worst'], w['false_sum']) <= FALSE else 'MISS')
        if s.g: r.update(slope_apart_pct=s.g['apart_pct'], one_slope=s.g['one_slope'], own_gradient='none' if not s.g['has_own'] else 'pass' if s.g['own_pct'] <= OWN else 'not judged' if s.g['ladder_pct'] > OWN else 'MISS', own_pct=s.g.get('own_pct'))
        c = {k: [d[k] for d in s.C if d.get(k) is not None] for k in sorted({k for d in s.C for k in d})}; r['counts'] = {k: [min(v), max(v)] for k, v in c.items() if v}; r['changes'] = [k for k, v in r['counts'].items() if v[0] != v[1]]; return r
def trend(rows, key='err_worst', by='dt'):         # the same run with steps (by='dt') or cells (by='cell') halved: does it fall? never: grows by over .2 points
    R = sorted(rows, key=lambda r: -r[by]); v = [r[key] for r in R]; return dict(by=by, key=key, values=v, ratios=[b/a if a else None for a, b in zip(v, v[1:])], falls=all(b <= SHRINK*a or b <= FORCE/5 for a, b in zip(v, v[1:])), grows=any(b > a+.2 for a, b in zip(v, v[1:])))
def append(row, f): open(f, 'a').write(json.dumps(row)+'\n')
def table(rows):
    K = ['form', 'test', 'point', 'cell', 'dt', 'err_mean', 'err_worst', 'force', 'jump_pct', 'is_jump', 'spread_pct', 'false_worst', 'false_sum', 'lost_sum', 'slope_apart_pct', 'own_gradient', 'counts', 'changes']; f = lambda v: '-' if v is None else '%.3g' % v if isinstance(v, float) else ' '.join('%s %g-%g' % (k, *z) for k, z in v.items()) if isinstance(v, dict) else ' '.join(v) if isinstance(v, list) else str(v); return '\n'.join(['| '+' | '.join(K)+' |', '|'+'---|'*len(K)]+['| '+' | '.join(f(r.get(k)) for k in K)+' |' for r in rows])
