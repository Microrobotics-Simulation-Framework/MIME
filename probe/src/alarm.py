"""alarm.py: for every run that wrote the force after each pass: the largest change by the last pass, % of the run's largest force so far (what a running program knows) and the steps over 1 %; then unique.py's job: runs that differ only in the first guess, largest difference of force"""
import json,glob,os,numpy as np
D={}
for f in sorted(glob.glob('seats/r11lie/runner_out/**/*.json',recursive=True)):
    try: R=json.load(open(f))
    except Exception: continue
    if 'books' in R and R['books'] and R['books'][0].get('passforce'): D[os.path.basename(f)[:-5]]=(R['point'],R['step'],np.array(R['force']),[np.array(x['passforce']) for x in R['books']])
    elif 'runs' in R and R['runs'] and R['runs'][0].get('pf') and R['runs'][0]['pf'][0]: r=R['runs'][0]; D[os.path.basename(f)[:-5]]=(R['point'],R['dt'],np.array(r['F']),[np.array(x) for x in r['pf']])
for n,(p,dt,Q,P) in D.items():
    if len(P[0])<2: continue
    S=np.array([np.maximum.accumulate(np.hypot(Q[:,3*b],Q[:,3*b+1])) for b in range(Q.shape[1]//3)]).T; m=lambda j:np.array([max(100*np.hypot(x[j][3*b]-x[j-1][3*b],x[j][3*b+1]-x[j-1][3*b+1])/S[i][b] for b in range(S.shape[1])) for i,x in enumerate(P)]); a=m(-1)[2:]
    print('%-22s %-8s %-5g passes %d  worst %7.3f %%  over 1 %% in %2d of %d steps'%(n,p,dt,len(P[0]),a.max(),(a>1).sum(),len(a)))
for s in('strand','three','pair','box-glide'):
    b='%s_H_p9'%s
    for g in(0,2):
        c='%s_H_g%d_p9'%(s,g)
        if b in D and c in D: A,B=D[b][2],D[c][2]; S=max(np.hypot(A[:,3*k],A[:,3*k+1]).max() for k in range(A.shape[1]//3)); d=100*abs(A-B)[:,[i for i in range(A.shape[1]) if i%3<2]].max(1)/S; print(s,'guess',g,'against today\'s, nine passes: worst step %.4f %%, mean %.4f'%(d.max(),d.mean()))
