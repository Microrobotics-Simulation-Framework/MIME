"""truth.py NAME...: runs of run.py against the sheet's reference (r10tst): end step worst, time mean; last pass's move of the flow (energy norm) and of the force, worst step"""
import sys,json,glob,os,numpy as np
sys.path.insert(0,'seats/r10tst/open'); import score10
F=lambda v:' '.join('%6.2f'%x for x in np.ravel(v))
for n in sys.argv[1:]:
    for f in sorted({os.path.basename(f):f for f in glob.glob('seats/r11lie/runner_out/**/%s.json'%n,recursive=True)}.values()):
        r=json.load(open(f))
        if 'books' not in r: continue
        s=score10.told(r['scene'],r['point'],r['t'],r['force']); b=r['books']; Q=np.array(r['force']); S=np.array([np.hypot(Q[:,3*i],Q[:,3*i+1]).max() for i in range(Q.shape[1]//3)]); pf=[np.array(x['passforce']) for x in b]; d=[max(100*np.hypot(p[-1][3*i]-p[-2][3*i],p[-1][3*i+1]-p[-2][3*i+1])/S[i] for i in range(len(S))) for p in pf if len(p)>1]; mv=np.array([x['moves'] for x in b])[3:]
        print('%-26s %s | end %s | mean %s | last move flow %.2f force %.3f mean %.3f | passes %s | %.0f s %s'%(os.path.basename(f)[:-5],r['step'],F(s['end_worst']),F(s['end_time_mean']),100*mv[:,-1].max(),max(d) if d else -1,np.mean(d) if d else -1,np.round(100*mv.max(0),2),np.median([x['wall'] for x in b]),r['end'][:30]))
