"""runset.py MINUTES PROGRAM ITEM ...: ITEM = ID or ID+arg+arg; runs PROGRAM on each in turn, one process an item; starts none after MINUTES; what is left goes to out/left.txt."""
import os, subprocess, sys, time
os.makedirs('out', exist_ok=True)
t0, end, left = time.time(), 60 * float(sys.argv[1]), []
for it in sys.argv[3:]:
    if time.time() - t0 > end:
        left.append(it)
        continue
    try:
        rc = subprocess.run([sys.executable, sys.argv[2]] + it.split('+'), timeout=60 * 60 - 60 - (time.time() - t0)).returncode
    except subprocess.TimeoutExpired:
        rc = 'time'
    if rc:
        print('FAILED', it, rc, flush=True)
        open('out/failed.txt', 'a').write('%s %s\n' % (it, rc))
if left:
    open('out/left.txt', 'w').write('\n'.join(left) + '\n')
    print('left', len(left), left)
