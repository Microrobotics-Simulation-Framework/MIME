"""python go2.py OUT.jsonl CASE ARMS key=val ... POSE ...   ARMS joined by /: P present writing; C own functions through the box path with every box its cell; F the same with rows by parts; O own boxes, one a leaf and material, rows by parts; X the same, a box for every connected bit; W functions in a box a bit, rows a leaf and material, else as Y; Y as X with the rows of leaves that hold two materials over the volume; Z as Y with the mass metric; V as X with rows 2, 3 over the volume; M as X with the mass metric"""
import sys, json, time, traceback, numpy as np, space as SP, tips, go
C = tips.C; WAY = dict(P=(0, 0, 0), C=(1, 0, 0), F=(1, 1, 1), O=(2, 1, 1), X=(3, 1, 1), Y=(3, 3, 1), W=(4, 3, 1), Z=(3, 3, 0), V=(3, 2, 1), M=(3, 1, 0))
if __name__ == '__main__':
    out, k, arms = sys.argv[1:4]; SP.ARM, SP.ZERO = 'B0', 1; kw = {}
    for a in sys.argv[4:]:
        if '=' in a:
            n, v = a.split('='); v = float(v); kw.update(dict(h=v, scale=v) if n == 'q' else {n: v}); continue
        tips.make(k); p = tuple(float(v) for v in a[2:].split(',')) if a[:2] == 'p:' else go.pose_of(k, a); ref = None
        for arm in arms.split('/'):
            SP.WAY = WAY[arm]; t = time.time()
            try: R = go.run25.run(C, k, p, **kw)
            except Exception as e: traceback.print_exc(limit=6); R = [dict(case=k, error=repr(e)[:300])]
            for r in R: r.update(pose_name=a, arm=arm, set=dict(kw)); r.pop('ug', None); r.pop('jump', None)
            open(out, 'a').write(json.dumps(R) + '\n'); r = R[0]; f = lambda t: ' '.join('%.8g' % (z['T' + t] if z.get('motion') == 'rotate' else z['F' + t][int(z.get('motion') != 'slide')]) for z in R if 'F' + t in z); q = lambda t: '%.1e' % (r['Q_left' + t] + r['Q_right' + t] - r.get('q_total', 0)) if 'Q_left' + t in r else ''
            print(k, arm, a, r.get('error', ''), 'L', r.get('levels'), 'n', r.get('unknowns'), 'it', r.get('iters'), r.get('stop_reached'), 'piv %.1e' % r.get('least_pivot', 0), 'x', *['%.0e' % r[z] for z in ('xmax', 'xmax_lu', 'xmax_direct') if z in r], 'tiny', *['%.0e' % z for z in r.get('tinies', [])[:2]], 'odd', r.get('odd'), r.get('odd_least'), 'box', r.get('boxed'), 'bits', r.get('bits'), 'row %.0e' % r.get('row_least', 0), 'Q', q(''), q('_lu'), q('_direct'), '| spd', f(''), '| lu', f('_lu'), '| dir', f('_direct'), '|', r.get('t_rows'), r.get('seconds'), round(time.time() - t), flush=True)
