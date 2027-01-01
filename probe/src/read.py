"""read.py DIR... [plant=%]: spread over the lies. For each run set: body turned, worst over steps and mean over steps of the half-range (max - min)/2 over the lies, force and torque of the strand and of the disc, % of fixed scales (the judges' largest force number of S1 by point)."""
import sys, json, glob, os, numpy as np
SC = dict(S1=dict(HARD=([187., 111.]), FLAGSHIP=[27., 28.], SLOW=[27., 28.]))
def main(a):
    pl = [float(z[6:]) for z in a if z.startswith('plant=')]; a = [z for z in a if '=' not in z]; fs = sorted({os.path.basename(f): f for d in a for f in glob.glob(d+'/**/*.json', recursive=True)}.values(), key=os.path.basename)
    for f in fs:
        try: R = json.load(open(f)); R['runs'], R['steps']
        except Exception: continue
        r = [x for x in R['runs'] if x['end'] == 'done']
        if not r: print(os.path.basename(f), 'nothing done', [x['end'] for x in R['runs']]); continue
        s = SC.get(R['scene'], {}).get(R['point']); F = np.array([x['F'] for x in r]); t = np.array(r[0]['t']); F0 = F[0]; k = slice(None)
        if R["steps"] > 16: k = t > .349
        m = abs(F0[k]); s = s or [np.hypot(m[:, 0], m[:, 1]).max(), np.hypot(m[:, 3], m[:, 4]).max()]; left = max(y[0] for x in r for z in x['res'] for y in z); bk = max(abs(z[0]/max(z[2], 1e-300)) for x in r for z in x['book'])
        if pl: F[len(F)//2, -1, 3] += pl[0]/100*s[1]
        o = []
        for b in list(range(len(R['sides'])))+[10, 11]:
            j = [i for i, x in enumerate(r) if all(z[1] == 0 or z[0] == b for z in x['lie'])]
            if len(j) < 2: continue
            E = (F[j].max(0)-F[j].min(0))/2; e = [100*np.hypot(E[k][:, 3*c], E[k][:, 3*c+1])/s[c] for c in (1, 0)]; tq = 100*abs(E[k][:, 2])/s[0]; o.append('turned %d (%d): strand %.2f / %.2f  disc %.2f / %.2f' % (b, len(j), e[0].max(), e[0].mean(), e[1].max(), e[1].mean())+('  steps '+' '.join('%.2f' % z for z in e[0]) if len(e[0]) < 9 else ''))
        print('%-34s n %d sides %s left %.0e book %.0e %3.0fs | F %s | %s' % (os.path.basename(f)[:-5], R['amounts'], R['sides'], left, bk, np.mean([x['sec'] for x in r]), np.round(F[0][-1, 3:5], 2), ' | '.join(o)))
main(sys.argv[1:])
