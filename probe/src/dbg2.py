import numpy as np, mg, rooms, sys, spec4
S=rooms.Room(**rooms.parse(sys.argv[1])); Lf=rooms.system(S)
for arm in sys.argv[2].split(","):
    print("ARM",arm)
    M=spec4.build(S,Lf,arm)
    for l,X in zip(M.lev,M.sels):
        print('level',l.M.K,'blocks',l.nb,'n',l.n,'patch',len(l.pl),'bad',l.badT[:4], 'Mc I', None)
        for i in sorted([i for i in X.info if 'ratio' in i],key=lambda i:-(i['ratio'] or [0])[0])[:40]: print(i['par_id'] if 'par_id' in i else i['par'],i.get('test'),'more',i['more'],i['nJ'],i['nC'],'cells',i['cells'],'sel',i['sel'],['%.2g'%x for x in i['ratio']],'left %.0e nost %d grew %d cut %s'%(i['left'],i['nost'],i['grew'],i['cut']))
    