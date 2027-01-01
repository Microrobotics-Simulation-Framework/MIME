"""settle.py NAME...: each step's moves of the flow, pass by pass, % of the flow (energy norm); the geometric mean cut a pass from the second on; steps whose move grows"""
import json,glob,sys,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for n in sys.argv[1:]:
    for f in sorted(glob.glob('seats/r11lie/runner_out/**/%s.json'%n,recursive=True)):
        r=json.load(open(f)); M=100*np.array([x['moves'] for x in r['books']])[1:]; t=r['t'][1:]; c=(M[:,1]/np.maximum(M[:,-1],1e-12))**(1/(M.shape[1]-2)); up=[(round(t[i],3),M[i].round(3).tolist()) for i in range(len(M)) if (M[i,2:]>M[i,1:-1]*1.0).any() and M[i,-1]>1e-2]
        print(n,'steps',len(M),'cut a pass: median %.1f least %.2f'%(np.median(c),c.min()),'last move over .1 %% in %d steps, worst %.2f'%((M[:,-1]>.1).sum(),M[:,-1].max())); [print('   grows at t',*u) for u in up[:8]]
