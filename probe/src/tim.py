"""python tim.py scene:rho:dt:nsteps .. : both forms one after the other on this machine, alone, one thread; seconds of the whole run and steps"""
import subprocess, sys, time, json, os
import rul, com, coat, core, pull, leanb, scenes
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); o = []
    for j in sys.argv[1:]:
        s, r, d, n = j.split(':')
        for rep in (0, 1):
            for f in ('rul', 'com'):
                for m in (n, '1'):
                    p = 'out/%s_%s_%s_%s.json' % (f, s, r, d); t = time.time(); c = subprocess.run([sys.executable, f+'.py', p, 'scene='+s, 'rho='+r, 'dt='+d]+['n='+m], capture_output=True, text=True); t = time.time()-t; v = json.load(open(p)); o.append(dict(form=f, scene=s, rho=r, dt=d, steps=len(v['rows']), sec=t, n=v['rows'][-1].get('n'), npt=v['rows'][-1].get('npt'), code=c.returncode)); print(o[-1], c.stderr[-300:], flush=True); json.dump(o, open('out/times.json', 'w'))
