"""writes arms_a.txt (card 1): 14 that missed, 10 that stopped, 9 rim cases; the penalty solver on 10 of them only."""
fail = 'g03_t03_half_L1 g03_t03_s1_L3 g03_t03_s1o3_L2 g03_t10_half_L0 g03_t10_half_L2 g03_t10_s1_L1 g03_t10_s1_L2 g03_t10_s1_L3 g10_t03_half_L2 g10_t10_half_L0 g10_t10_half_L1 g10_t10_half_L2 g10_t10_s0_L2 g10_t10_s1_L3'.split()
ok = 'g03_t03_s1_L2 g03_t03_half_L2 g03_t10_half_L1 g03_t10_s1o2_L2 g03_t10_s0_L2 g10_t03_s1_L1 g10_t03_s1_L3 g10_t10_s1_L2 g10_t10_s0_L1 g10_t10_s1o3_L2'.split()
rim = 'g03_t03_rim3 g03_t03_rim4 g03_t10_rim3 g03_t10_rim3o2 g03_t10_rim4 g03_t10_rim4o2 g03_t10_rim4o3 g10_t03_rim3 g10_t03_rim4'.split()

few = 'g03_t10_s1_L1 g03_t10_s1_L2 g03_t10_s1_L3 g03_t03_s1o3_L2 g03_t10_half_L0 g10_t10_half_L0 g10_t10_half_L1 g03_t03_s1_L2 g10_t03_s1_L1 g03_t03_rim4'.split()


def keys():
    """case name -> its keys, from cases.txt (the helix seat's arms files, hand cut left out)"""
    return dict(l.strip().split(' ', 1) for l in open('cases.txt'))


if __name__ == '__main__':
    s = keys()
    a = ['%s_%s: mkdir -p out && python arm.py out/%s_%s.json set=%s %s' % (n, k[0], n, k[0], k, s[n]) for k, q in (('rows', fail + ok + rim), ('whole', few)) for n in q]
    open('arms_a.txt', 'w').write('\n'.join(a) + '\n')
    a = ['%s_q: mkdir -p out && python arm.py out/%s_q.json set=rows only=settled lift=1 %s' % (n, n, s[n]) for n in 'g03_t03_s1_L1 g03_t03_s1_L2 g03_t03_rim3 g03_t03_rim4'.split()]
    open('arms_q.txt', 'w').write('\n'.join(a) + '\n')
    open('arms_t.txt', 'w').write('' or a[0] + '\n')
