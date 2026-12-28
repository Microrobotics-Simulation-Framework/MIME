"""makes mform_srf.py from mform_r6uni.py: the outline's motion by jets at far nodes"""
t = open('mform_r6uni.py').read()
def rep(a, b, n=1):
    global t; assert t.count(a) == n, (t.count(a), a); t = t.replace(a, b)
rep("nlam=E_('NLAM', .25))", "nlam=E_('NLAM', .25), D=E_('D', .5), bend=E_('BEND', .5), g=E_('G', 4.), cor=E_('COR', 2.), nf=E_('NF', 3), flat=E_('FLAT', 0), rows=E_('ROWS', 3), gr=E_('GR', .25), two=E_('TWO', 1), td=E_('TD', 3), win=E_('WIN', 0.))\nimport jets")
i = t.index("    def runs(s):"); j = t.index("    def region(s, r):"); t = t[:i]+"    def runs(s): jets.runs(s, OPT)\n"+t[j:]
rep("key if key[0] == 'v'", "", 0)
# cells: helper points' cubics are read off the jets
rep("""                    for (c, k), q in g.keys.items():
""", """                    for c, cols, Y in jets.gather(s, g, K, x): ix += cols; J.append(pr(H[c], Y))
                    for (c, k), q in g.keys.items():
                        if k[0] not in 'wr': continue
""")
rep("""                        if k[0] in 'wr': i_, Y = s.owner(k, x)
                        else: b = s.col[k]; i_, Y = list(range(b, b+s.npo)), s.pol(x, s.at[k])
""", "                        i_, Y = s.owner(k, x)\n")
rep("nodes=len(s.at))", "nodes=len(s.mas), own=6*len(s.mas)+s.extra, helpers=len(s.at))")
rep("*g.tab[9:], s.tz, s.tc, ns)", "*g.tab[9:], s.tz, s.tc, ns)\n                    if OPT['win']: S = np.concatenate([S]+[mulj(H[c], q).T[:, None] for c, q in jets.window(s, g, K, D, iW, x, OPT['win']*h)], 1)")
rep("K, D, _ = uk.fill(", "K, D, iW = uk.fill(")
open('mform_srf.py', 'w').write(t)
