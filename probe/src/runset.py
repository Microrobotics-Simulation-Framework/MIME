"""runset.py MINUTES ITEM ...: ITEM = CASE or CASE+arg+arg; runs m3.py on each in turn, one process an item; starts none after MINUTES; what is left goes to out/left.txt."""
import os, subprocess, sys, time
os.makedirs('out', exist_ok=True)
t0, end, left = time.time(), 60 * float(sys.argv[1]), []
for it in sys.argv[2:]:
    if time.time() - t0 > end:
        left.append(it)
        continue
    r = subprocess.run([sys.executable, 'm3.py'] + it.split('+'), timeout=1500)
    if r.returncode:
        print('FAILED', it, r.returncode, flush=True)
        open('out/failed.txt', 'a').write(it + '\n')
if left:
    open('out/left.txt', 'w').write('\n'.join(left) + '\n')
    print('left', len(left))
