"""python pools.py N case:level:dt[:be] ..: runs of move2.py, N at once"""
import sys, os, subprocess
from concurrent.futures import ThreadPoolExecutor
import move2, softfe, fsoft
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True)
    def go(j): c, l, d, *r = j.split(':'); p = subprocess.run([sys.executable, 'move2.py', 'out/%s_%s_%s%s.npz' % (c, l, d, ''.join('_'+z for z in r)), c, l, d, *r], capture_output=True, text=True); return j+'\n'+p.stdout[-1500:]+p.stderr[-800:]
    with ThreadPoolExecutor(int(sys.argv[1])) as ex:
        for z in ex.map(go, sys.argv[2:]): print(z, flush=True)
