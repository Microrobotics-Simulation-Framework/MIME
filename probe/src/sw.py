"""Does the end place jump as the load is moved a little? python sw.py OUT cases=U0,X2 acc=1e-2,1e-3 n=121 wide=.01"""
import sys; from lo import *
if __name__ == '__main__':
    np.seterr(all='ignore'); kw = dict(a.split('=') for a in sys.argv[2:]); out = []; n = int(kw.get('n', 121)); w = float(kw.get('wide', .01))
    for c in kw['cases'].split(','):
        for g, a, fx in [('wave', float(z), -1) for z in kw.get('acc', '1e-2,1e-3').split(',')] + [('none', 1e-2, 3)]:
            Y = []; K = []; Q = []
            for p in 1 + np.linspace(-w, w, n):
                o = run(c[0], int(c[1:]), g, a, fixed=fx, check=False, top=p, budget=30000, tmax=20); Y.append(o['end'] if o['stop'] == 'end' else None); K.append(tuple(d['k'] for d in o['rows'])); Q.append(o['W']['neg'])
                if len(Y) == 4 and not any(Y): break
            s = o['size']; J = []
            for i in range(1, len(Y) - 1):
                if Y[i] and Y[i-1] and Y[i+1]: J.append((far(np.array(Y[i]), np.array(Y[i+1]))/s, K[i] != K[i+1], Q[i] != Q[i+1]))
            if not J: print(c, g, a, 'no end'); continue
            q = np.array(J); f = q[q[:, 1] == 0, 0]; ch = q[q[:, 1] == 1, 0]; ng = q[q[:, 2] == 1, 0]; print(c, g, a, 'pairs', len(q), 'step pattern changed', len(ch), 'typical move %.2e' % np.median(q[:, 0]), 'largest same pattern %.2e' % (f.max() if len(f) else 0), 'largest changed %.2e' % (ch.max() if len(ch) else 0), 'over allowance acc x N: %.3f' % ((ch.max() if len(ch) else 0)/a/o['N']), 'matrix test changed', len(ng), '%.2e' % (ng.max() if len(ng) else 0), flush=True); out.append((c, g, a, fx, o['N'], q.tolist()))
            json.dump(out, open(sys.argv[1] + '.json', 'w'))
