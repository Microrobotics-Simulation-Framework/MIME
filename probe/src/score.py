"""Scoring of a code against a reference file.  python score.py REF.json CODE.json [half]
CODE.json: dict([force='end' (default): force at the end of a step | 'mean': mean force over the step,] rows=[dict(t, F=[[fx,fy,torque] a body: force OF THE FLUID ON THE BODY], U, Q=[[x,y,angle] of the centre], K, Kb, D [, vol] [, P = the code's own mean power put in over the step: give it with force='mean' or a rule of more than one stage])]) one row a step, first row t=0.
Lines (SCORE.md): 1 false jump 2 %; 2 force 5 %; 3 volume 1e-3; 4 no false gain; 5 free bodies: speed, place, turning momentum 5 %."""
import sys, json, numpy as np
from scipy.interpolate import CubicSpline
import scenes as sn
def interp(R, k, t):
    T = np.array(R['t']); Y = np.array(R[k], float); o = np.full((len(t), Y.shape[1]), np.nan); ev = R['events']
    for a, b in zip(ev, ev[1:]+[1e9]):
        i = (T > a+1e-10) & (T <= b+1e-10); q = (t > a+1e-10) & (t <= b+1e-10); s = lambda x: np.log(np.maximum(x-a, 1e-12)); j = np.flatnonzero(i)[1:]      # first tiny step after an event left out: it may hold a pulse
        if q.any(): o[q] = CubicSpline(s(T[j]), Y[j])(s(np.clip(t[q], T[j][0], T[j][-1])))
    return o
def score(R, C, half=False):
    sc = R['scene']; B = sc['bodies']; nb = len(B); r = C['rows']; T = np.array([z['t'] for z in r]); t = T[1:]; ev = R['events']; n = len(t); w = np.ones((nb, 3)); I0 = np.array([z['F'] for z in r], float)[1:].reshape(n, nb, 3)
    for k, b in enumerate(B): w[k, 2] = 1/(b['shape'][1] if b['shape'][0] == 'disc' else np.hypot(*np.array(b['shape']).T).max())
    G = interp(R, 'F', t).reshape(n, nb, 3); E = interp(R, 'eF', t).reshape(n, nb, 3); hit = np.array([any(a-1e-10 <= e < b-1e-10 for e in ev) for a, b in zip(T, t)])
    # a step that holds a sudden start or stop: the mean force over the step (from the impulse) is what a code can know
    J = interp(R, 'I', T[1:]).reshape(n, nb, 3); J = np.concatenate([np.zeros((1, nb, 3)), J])
    if C.get('force', 'end') == 'mean': mid = interp(R, 'eF', (T[1:]+T[:-1])/2).reshape(n, nb, 3); E = np.maximum(E, mid)
    for i in range(n) if C.get('force', 'end') == 'mean' else np.flatnonzero(hit): G[i] = (J[i+1]-J[i])/(t[i]-T[i])
    G, E, F = G*w, abs(E)*w, I0*w; e = F-G; nrm = lambda x: np.linalg.norm(x, axis=2); gn = nrm(G); rms = np.sqrt((gn[~hit]**2).mean(0)); S = np.maximum(rms, gn); FLOOR = .003; near = hit.copy(); near[1:] |= hit[:-1]; near[2:] |= hit[:-2]
    ua = R.get('unsure_after'); good = ~hit if ua is None else ~hit & (t <= ua+1e-9)       # after a stop in thin-layered flow the methods stand 1 to 4 % apart: told, not judged
    o = dict(scene=sc['name'], rho=sc['rho'], reynolds=max(R['reynolds']), steps=n); er, ee = nrm(e)/S, np.maximum(nrm(E)/S, FLOOR); use = good[:, None] & (3*ee < .05); o['force_rms'] = float(np.max(np.sqrt((nrm(e)[good]**2).mean(0))/rms)); o['force_worst'] = float(er[use].max()) if use.any() else None; o['force_worst_at'] = float(t[np.where(use, er, -1).max(1).argmax()]); o['steps_not_judged'] = int((~use).any(1).sum()); o['ref_error_rms'] = float(np.max(np.sqrt((nrm(E)[~hit]**2).mean(0))/rms)); o['first_step_mean'] = float(er[hit].max()) if hit.any() else None
    d2 = np.full((n, nb), np.nan); d1 = d2.copy(); d1[1:] = nrm(e[1:]-e[:-1])/S[1:]; d2[1:-1] = nrm(e[2:]-2*e[1:-1]+e[:-2])/S[1:-1]; k = np.array([near[max(i-1, 0):i+2].any() for i in range(n)]); d1[k | ~good] = d2[k | ~good] = np.nan
    f = lambda x: float(np.nanmax(x)) if np.isfinite(x).any() else None; o['jump_first'], o['jump_second'] = f(d1), f(d2)
    K = np.array([z['K']+z.get('Kb', 0) for z in r]); D = np.array([z['D'] for z in r]); gain = 0.; work = 0.; tot = 0.
    for i in range(n):
        P = r[i+1]['P'] if 'P' in r[i+1] else sum(-np.dot(r[i+1]['F'][k], r[i+1]['U'][k]) if 'law' in b else np.dot(b['load'], r[i+1]['U'][k]) for k, b in enumerate(B)); dt = t[i]-T[i]; g = K[i+1]-K[i]-dt*(P-D[i+1]); gain = max(gain, g); tot += g; work += dt*(abs(P)+D[i+1])
    size = max(K.max(), work); o['false_gain_worst_step'] = gain/size; o['balance_total'] = tot/size; Kr = interp(R, 'K', t)[:, 0]+interp(R, 'Kb', t)[:, 0]; o['energy_end'] = float(K[-1]/Kr[-1]-1)
    if any('free' in b for b in B):
        Uc = np.array([z['U'] for z in r], float)[1:].reshape(n, nb, 3)/w; Ur = interp(R, 'U', t).reshape(n, nb, 3)/w; eU = interp(R, 'eU', t).reshape(n, nb, 3)/w; Qc = np.array([z['Q'] for z in r], float)[1:].reshape(n, nb, 3); Qr = interp(R, 'Q', t).reshape(n, nb, 3)
        i = [k for k, b in enumerate(B) if 'free' in b]; v = max(nrm(Ur)[:, i].max(), 1e-9); q0 = np.array([[*b['c'], b['th']] for b in B]); way = max(np.linalg.norm((Qr-q0)[:, i]/w[i], axis=2).max(), 1e-9)
        o['speed_worst'] = float(nrm(Uc-Ur)[:, i].max()/v); o['speed_end'] = float(nrm(Uc-Ur)[-1, i].max()/v); o['speed_ref_error'] = float(nrm(eU)[:, i].max()/v); o['place_end'] = float(np.linalg.norm((Qc-Qr)[-1, i]/w[i], axis=1).max()/way); s = max(abs(Ur[:, i, 2]).max(), 1e-9); o['turning_momentum_end'] = float(abs(Uc-Ur)[-1, i, 2].max()/s)
    vol = max([z['vol'] for z in r if 'vol' in z], default=None); o['volume'] = vol
    L = dict(force=None if o['ref_error_rms']*3 > .05 or o['force_worst'] is None else o['force_rms'] < .05 and o['force_worst'] < .05, jump=None if o['jump_second'] is None or o['ref_error_rms'] > .02 else o['jump_second'] < .02, gain=o['false_gain_worst_step'] < 1e-4, volume=None if vol is None else vol < 1e-3)
    if 'speed_worst' in o: L['free'] = None if 3*o['speed_ref_error'] > .05 else max(o['speed_worst'], o['place_end'], o['turning_momentum_end']) < .05
    o['lines'] = L; return o
if __name__ == '__main__':
    o = score(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
    for k, v in o.items(): print('%-22s %s' % (k, '%.4g' % v if isinstance(v, float) else v))
