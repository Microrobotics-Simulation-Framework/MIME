"""go.py OUT 'CASE FORM k=v ...' ...: runs each alone, one after the other; the parent reads the child's highest resident size and time from wait4"""
import sys, os, json, time
out = []
for j in sys.argv[2:]:
    env = dict(os.environ); w = j.split(); e = [x for x in w if x.split('=')[0] in ('SP', 'QRD', 'NQ', 'FORCE')]; w = [x for x in w if x not in e]; env.update(dict(x.split('=') for x in e)); env.setdefault('NQ', '6'); t = time.time(); pid = os.posix_spawn(sys.executable, [sys.executable, '-W', 'ignore', 'one.py', 'tmp.json'] + w, env); _, st, ru = os.wait4(pid, 0); o = json.load(open('tmp.json')) if st == 0 else dict(failed=st)
    o.update(job=j, env={x.split('=')[0]: x.split('=')[1] for x in e}, whole=ru.ru_maxrss * 1024, cpu=ru.ru_utime + ru.ru_stime, wall=time.time() - t); out.append(o); json.dump(out, open(sys.argv[1], 'w')); os.path.exists('tmp.json') and os.remove('tmp.json')
    print(j, 'failed' if 'failed' in o else [round(o['R'][i][i], 4) for i in range(6)] if 'R' in o else '', 'peak %.3f base %.3f GB' % (o['whole'] / 1e9, o.get('base', 0) / 1e9), {k: round(v, 1) for k, v in o.get('t', {}).items()}, 'steps', o.get('steps'), 'vol err %.1e' % (o['vol'] - o['wet']) if 'vol' in o else '', flush=True)


def needs():                                                    # tells the launch tool what one.py loads
    import one, tod, mix, geo, cases_x
