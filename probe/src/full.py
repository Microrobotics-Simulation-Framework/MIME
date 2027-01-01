"""full.py POINT FILE...: runs on the judges' own march against the truth and each other, from t .35 on: of the strand's force (x, y) and the disc's, % of the largest true; per run worst / mean of the error; then the mark (half of max - min over the lies). Reads lie.py's files and build 1's (b1_*)."""
import sys,json,glob,numpy as np
from scipy.interpolate import CubicSpline as CS
T=json.load(open('seats/r10ju3/truth/S1__%s__ju3.json'%sys.argv[1])); C=CS(T['t'],T['v'])
for n in sys.argv[2:]:
    for f in sorted(glob.glob('seats/r11lie/runner_out/**/%s.json'%n,recursive=True)):
        R=json.load(open(f)); 
        if 'runs' in R: F=np.array([x['F'] for x in R['runs'] if x['end']=='done']); t=np.array(R['runs'][0]['t']); L=[x['lie'] for x in R['runs']]
        else: F=np.array([x for x in R['F'] if not isinstance(x,str)]); t=np.array(R['t'])[:F.shape[1]]; L=list(range(len(F)))
        k=t>.349; G=C(t); S=[np.hypot(*G[k][:,3*b:3*b+2].T).max() for b in (0,1)]; e=lambda D,b:100*np.hypot(D[...,3*b],D[...,3*b+1])[...,k]/S[b]
        print(f.split('/')[-1],'t to %.2f'%t[-1],'n',len(F)); E=F-G
        print('   error strand worst',np.round(e(E,1).max(1),1),'mean',np.round(e(E,1).mean(1),1),'| of the mean over lies %.1f / %.1f'%(e(E.mean(0),1).max(),e(E.mean(0),1).mean()))
        H=(F.max(0)-F.min(0))/2; print('   mark: strand %.2f / %.2f  disc %.2f / %.2f'%(e(H,1).max(),e(H,1).mean(),e(H,0).max(),e(H,0).mean()))
