"""control: the adapter against the frozen code's own driver on the same scenes; and the two truths"""
import sys, json, math, numpy as np, scene as S, mesh as ME, ff as FF
SRC, CORES = FF.Src, FF.cores
import mform_faces as A, mscene as ms, mref
FSRC, FCOR = FF.Src, FF.cores
def twin(name):
    s = S.make(name); room = [s.P[f[1]] for f in s.F if f[4] == -1]; R = np.array(room); B = []
    r = s.R[1]; fs = [f for f in s.F if f[3] == 1]
    if fs[0][0] == 'A': c = fs[0][5]; P = ms.disc(c[0], c[1], c[2], 480)
    else: P = np.array([s.P[f[1]] for f in fs])
    m = ms.mat(None if r['kind'] == 'rigid' else r['mu'], r['K'] if r['kind'] == 'swell' else None, k=r['al']); c = ms.cen(P); ar = ms.area(P)
    if r['kind'] == 'rigid': f0 = np.array(r['F'][:2])/ar; q = r['F'][2]; I = sum(((np.array(p)-c)@(np.array(p)-c)+(np.array(p)-c)@(np.array(z)-c)+(np.array(z)-c)@(np.array(z)-c))*((p-c)[0]*(z-c)[1]-(p-c)[1]*(z-c)[0]) for p, z in zip(P, np.roll(P, -1, 0)))/12; M = q/I*np.array([[0, -1], [1, 0]])
    else: f0, M = np.array(r['f']), np.zeros((2, 2))
    return s, dict(name=name, tag='ctl', room=R.tolist(), open=[], fluid=ms.mat(), bodies=[dict(poly=P.tolist(), mat=m)], loads=[dict(body=0, f0=f0.tolist(), A=M.tolist(), c=c.tolist())], given=[None], drive=[], a=0.)
out = open('ctl.jsonl', 'a')
for n in sys.argv[1:]:
    s, sc = twin(n); m = ME.build(s, .7, .4)
    FF.Src, FF.cores = SRC, CORES; z = FF.Form(s, 1., (.37, .21)).solve(*m[:3], d=5); t = ME.solve(s, *m, d=5)['P']
    FF.Src, FF.cores = FSRC, FCOR; a = A.solve(sc, 1., (.37, .21), fine=.7, d=5); r = mref.sample(sc, mref.Ref(sc, .7))['P'][0, 0]
    d = dict(scene=n, frozen_err=100*(z['P']/t-1), adapter_err=100*(a.P[0, 0]/r-1), truths=100*(t/r-1), adapter_vs_frozen=100*(a.P[0, 0]/z['P']-1), n=[z['n'], a.info['unknowns']]); print(json.dumps(d), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
