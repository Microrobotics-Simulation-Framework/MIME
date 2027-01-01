"""zig.py NAME...: the lies' differences from lie 0 (force of the strand, % of 111) split in time: zigzag = half of what a step differs from the mean of its neighbours; slow = the mean of (neighbours, step twice). rms and worst over steps and lies"""
import json,glob,sys,numpy as np
for n in sys.argv[1:]:
    for f in sorted(glob.glob('seats/r11lie/runner_out/**/%s.json'%n,recursive=True)):
        R=json.load(open(f)); F,t,L=(np.array([x['F'] for x in R['runs']]),np.array(R['runs'][0]['t']),[x['lie'] for x in R['runs']]) if 'runs' in R else (np.array(R['F']),None,None); t=np.array(R['t'])[:F.shape[1]] if t is None else t; D=100*(F[1:]-F[:1])[...,3:5]/111; z=(D[:,1:-1]-(D[:,:-2]+D[:,2:])/2)/2; s=D[:,1:-1]-z; k=t[1:-1]>.349; w=lambda A:'%.2f / %.2f'%(np.hypot(*np.moveaxis(A[:,k],2,0)).max(),np.sqrt((A[:,k]**2).sum(2).mean()))
        print('%-16s zigzag worst / rms %s   slow %s'%(f.split('/')[-1][:-5],w(z),w(s)),end=''); print('' if L is None else '   | '+'  '.join('%s zig %.2f slow %.2f'%(l[0],np.sqrt((z[i][k]**2).sum(1).mean()),np.sqrt((s[i][k]**2).sum(1).mean())) for i,l in enumerate(L[1:])))
