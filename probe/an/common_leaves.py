"""int2: per arm, the leaves present in BOTH records that differ (time/memory/code ignored as cmprec), and the new/gone leaf names.
usage: python3 -I common_leaves.py A.jsonl B.jsonl"""
import sys, json, collections, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmprec import leaves, ignored, KEYF, SKIP_STAGES   # noqa: E402


def load(f):
    out = {}; seen = collections.Counter()
    for l in open(f):
        r = json.loads(l)
        if r.get('stage') in SKIP_STAGES:
            continue
        k = tuple(str(r.get(x)) for x in KEYF); seen[k] += 1; out[k + (seen[k],)] = r
    return out


A, B = load(sys.argv[1]), load(sys.argv[2]); chg = collections.Counter(); new = collections.Counter(); gone = collections.Counter(); ex = {}
for k in set(A) & set(B):
    la = {p: v for p, v in leaves(A[k]).items() if not ignored(p)}; lb = {p: v for p, v in leaves(B[k]).items() if not ignored(p)}
    for p in set(la) & set(lb):
        if la[p] != lb[p]:
            g = (k[0], k[1], p.split('[')[0]); chg[g] += 1; ex.setdefault(g, (la[p], lb[p]))
    for p in set(lb) - set(la):
        new[p.split('[')[0].split('/')[1]] += 1
    for p in set(la) - set(lb):
        gone[p.split('[')[0].split('/')[1]] += 1
print('records A %d B %d common %d; only A %d only B %d' % (len(A), len(B), len(set(A) & set(B)), len(set(A) - set(B)), len(set(B) - set(A))))
for g, n in sorted(chg.items()):
    a, b = ex[g]; print('  CHANGED %s x%d: %s -> %s' % ('/'.join(g), n, str(a)[:60], str(b)[:60]))
print('  new top keys:', dict(new)); print('  gone top keys:', dict(gone))
