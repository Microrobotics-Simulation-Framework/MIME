"""runset.py MINUTES ITEM ...: ITEM = CASE or CASE+arg+arg; runs m2.py on each in turn, one process an item; starts none after MINUTES; what is left goes to out/left.txt."""
import json, os, subprocess, sys, time
os.makedirs('out', exist_ok=True)
t0, end, left = time.time(), 60 * float(sys.argv[1]), []
todo = list(sys.argv[2:])
while todo:
    it = todo.pop(0)
    auto = it.startswith('AUTO+')
    it = it[5:] if auto else it
    if time.time() - t0 > end:
        left.append(it)
        continue
    r = subprocess.run([sys.executable, 'm2.py'] + it.split('+'), timeout=1500)
    if r.returncode:
        print('FAILED', it, r.returncode, flush=True)
        open('out/failed.txt', 'a').write(it + '\n')
    elif auto and json.load(open('out/%s.json' % it))['loads']['six']['steps'] is None:
        os.rename('out/%s.json' % it, 'out/%s__first.json' % it)
        todo = [it + '+--arm+' + x + '+--seeds+2' for x in ('base', 'weak:5', 'chase:8', 'kcut:1e-8:all', 'strong:5', 'rank:2:8')] + todo
if left:
    open('out/left.txt', 'w').write('\n'.join(left) + '\n')
    print('left', len(left))
