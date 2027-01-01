"""each.py NAME...: every lie's force on the strand (x) less the first lie's, % of the judges' largest"""
import json,glob,sys,numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for n in sys.argv[1:]:
    R=json.load(open(glob.glob('seats/r11lie/runner_out/**/%s.json'%n,recursive=True)[0])); S=111. if R['point']=='HARD' else 28.; print(n); F=np.array([x['F'] for x in R['runs'] if x['end']=='done'])
    for x,f in zip(R['runs'],F): print(x['lie'],100*(f[:,3]-F[0,:,3])/S,100*(f[:,4]-F[0,:,4])/S)
