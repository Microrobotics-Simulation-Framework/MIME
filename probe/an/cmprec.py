"""int: whole-record comparison of two jsonl outputs (from g1ra's cmp85.py, the same keys and leaf rules). Records keyed (stage, name,
pose, arm, form, label, end, column, yarm, reg, cfg) and occurrence; per key every leaf compared, time and memory leaves ignored
(cmp85's: key 't', 'rss_gb', 't_*', '*_s'), and the 'start'/'code' records apart (their sha256 maps differ by construction).
Keys on one side only are listed (NEW, GONE); differing keys grouped by (stage, test name) with the largest relative leaf difference
and every verdict change. --strip-override drops the leaf 'override' (a comparison arm's name) and 'registry' records before
comparing; --pose-map 'a/b=a' renames poses in the second file (the as-built control's labels).
usage: python3 -I cmprec.py A.jsonl B.jsonl [--strip-override] [--pose-map X=Y,...] [--quiet]
exit 0 iff no difference."""
import json, sys, collections
KEYF = ('stage', 'name', 'pose', 'arm', 'form', 'label', 'end', 'column', 'yarm', 'reg', 'cfg')
SKIP_STAGES = ('code', 'start')


def leaves(d, pre=''):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(leaves(v, pre + '/' + str(k)))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(leaves(v, pre + '[' + str(i) + ']'))
        if not d:
            out[pre] = []
    else:
        out[pre] = d
    return out


def ignored(path):
    last = path.split('/')[-1].split('[')[0]
    return last in ('t', 'rss_gb') or last.startswith('t_') or last.endswith('_s')


def recs(f, strip=False, pmap=None):
    out = collections.OrderedDict(); cnt = collections.Counter(); skipped = []
    for l in open(f):
        r = json.loads(l)
        if r.get('stage') in SKIP_STAGES:
            skipped.append(r); continue
        if strip:
            if r.get('stage') == 'registry':
                continue
            r.pop('override', None)
            if isinstance(r.get('spec'), dict):
                r['spec'].pop('override', None)
        if pmap and isinstance(r.get('pose'), str):
            r['pose'] = pmap.get(r['pose'], r['pose'])
        if pmap and isinstance(r.get('cfg'), str) and r['cfg'] in pmap:
            r['cfg'] = pmap[r['cfg']]
        k = tuple(str(r.get(x)) for x in KEYF); cnt[k] += 1; out[k + (cnt[k],)] = r
    return out, skipped


def rel(x, y):
    if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return 0.0 if x == y else float('inf')
    return abs(x - y) / max(abs(x), abs(y), 1e-300) if x != y else 0.0


def short(k):
    return '/'.join(x for x in k[:-1] if x != 'None') + ('#%d' % k[-1] if k[-1] > 1 else '')


def compare(a, b, strip=False, pmap=None, quiet=False):
    (A, sa), (B, sb) = recs(a, strip), recs(b, strip, pmap)
    only_a = [k for k in A if k not in B]; only_b = [k for k in B if k not in A]; diff = {}
    for k in A:
        if k not in B:
            continue
        la = {p: v for p, v in leaves(A[k]).items() if not ignored(p)}; lb = {p: v for p, v in leaves(B[k]).items() if not ignored(p)}
        d = {p: (la.get(p, '<none>'), lb.get(p, '<none>'), rel(la.get(p), lb.get(p)) if p in la and p in lb else float('inf'))
             for p in set(la) | set(lb) if la.get(p, '<none>') != lb.get(p, '<none>')}
        if d:
            diff[k] = d
    vch = [(short(k), A[k].get('verdict'), B[k].get('verdict')) for k in diff if 'verdict' in A[k] and A[k].get('verdict') != B[k].get('verdict')]
    print('records %d / %d; only A %d, only B %d, differing %d; verdict changes %d' % (len(A), len(B), len(only_a), len(only_b), len(diff), len(vch)))
    grp = collections.defaultdict(list)
    for k in only_b:
        grp[('NEW', k[0], k[1])].append(k)
    for k in only_a:
        grp[('GONE', k[0], k[1])].append(k)
    for k in diff:
        grp[('DIFF', k[0], k[1])].append(k)
    if not quiet:
        for g, ks in sorted(grp.items()):
            line = '   %s %s %s x%d' % (g[0], g[1], g[2] if g[2] != 'None' else '', len(ks))
            if g[0] == 'DIFF':
                w = max(((p, v) for k in ks for p, v in diff[k].items()), key=lambda pv: pv[1][2])
                line += ' worst rel %.2e at %s (%r -> %r)' % (w[1][2], w[0], str(w[1][0])[:60], str(w[1][1])[:60])
                line += ' leaves %s' % sorted({p.split('[')[0] for k in ks for p in diff[k]})[:10]
            elif g[1] == 'test':
                line += ' ' + str(sorted({str((B if g[0] == 'NEW' else A)[k].get('verdict')) for k in ks}))
            print(line)
        for v in vch:
            print('   VERDICT %s: %s -> %s' % v)
    return len(only_a) + len(only_b) + len(diff), vch


if __name__ == '__main__':
    args = sys.argv[1:]; strip = '--strip-override' in args; quiet = '--quiet' in args
    pm = None
    if '--pose-map' in args:
        pm = dict(x.split('=') for x in args[args.index('--pose-map') + 1].split(','))
    pos = [x for i, x in enumerate(args) if not x.startswith('--') and (i == 0 or args[i - 1] != '--pose-map')]
    n, _ = compare(pos[0], pos[1], strip, pm, quiet)
    sys.exit(1 if n else 0)
