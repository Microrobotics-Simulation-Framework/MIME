hno	python qs.py n=4,8,16,32 'small={"gap":0.1}' wall=harm ds=2 film=none arms=n,s,c tag=small gap=0.1
hlat	python qs.py n=4,8,16 'small={"gap":0.1}' wall=harm ds=2 film=joint,elim,elimT mode=2 arms=n,s,c tag=small gap=0.1
hpol	python qs.py n=4,8,16,32 'small={"gap":0.1}' wall=harm ds=2 film=joint,elim,elimT mode=0 arms=n,s,c tag=small gap=0.1
hspl	python qs.py n=4,8,16,32 'small={"gap":0.1}' wall=harm ds=2 film=elim,elimT mode=1 arms=n,s,c tag=small gap=0.1
hpt	python qs.py n=4,8,16 'small={"gap":0.1}' wall=harm ang=35 axis=[1,2,3] ds=2 film=none,elim,elimT mode=0 arms=n,s,c tag=turned gap=0.1
hst	python qs.py n=4,8,16 'small={"gap":0.1}' wall=harm ang=35 axis=[1,2,3] ds=2 film=elim,elimT mode=1 arms=n,s,c tag=turned gap=0.1
ho2	python qs.py n=4,8,16 'small={"gap":0.1}' wall=harm o=0.71 ds=2 film=none,elimT mode=1 arms=n,s,c tag=place2 gap=0.1
hg2	python qs.py n=4,8,16 'small={"gap":0.01}' wall=harm ds=2 film=none,elim,elimT mode=1 arms=n,s,c tag=thin gap=0.01
hg2p	python qs.py n=4,8,16 'small={"gap":0.01}' wall=harm ds=2 film=none,elim,elimT mode=0 arms=n,s,c tag=thin gap=0.01
htwo	python qs.py n=4,8,16 'small={"gap":0.1,"two":1}' wall=harm ds=2 film=none,elim,elimT mode=1 arms=n,s,c tag=two gap=0.1
hw3	python qs.py n=4,8,16 'small={"gap":0.1}' wall=harm ds=2 w=3 ws=3 film=none,elimT mode=1 arms=n,s,c tag=small gap=0.1
hd5	python qs.py n=4,8,16 'small={"gap":0.1}' wall=harm ds=5 film=none,elimT mode=1 arms=s,c tag=small gap=0.1
hm	python qs.py n=4,8,16 'small={"gap":0.1}' wall=harm ds=2 mass=100 film=none,elimT mode=1 arms=n,s,c tag=dense gap=0.1
hm4	python qs.py n=4,8,16 'small={"gap":0.1}' wall=harm ds=2 mass=10000 film=none,elimT mode=1 arms=n,s,c tag=dense gap=0.1
cno	python qs.py n=4,8,16,32 'small={"gap":0.1}' wall=cut ds=2 film=none arms=n,s,c tag=small gap=0.1
clat	python qs.py n=4,8,16 'small={"gap":0.1}' wall=cut ds=2 film=joint,elim,elimT mode=2 arms=n,s,c tag=small gap=0.1
cpol	python qs.py n=4,8,16,32 'small={"gap":0.1}' wall=cut ds=2 film=joint,elim,elimT mode=0 arms=n,s,c tag=small gap=0.1
cspl	python qs.py n=4,8,16,32 'small={"gap":0.1}' wall=cut ds=2 film=elim,elimT mode=1 arms=n,s,c tag=small gap=0.1
cpt	python qs.py n=4,8,16 'small={"gap":0.1}' wall=cut ang=35 axis=[1,2,3] ds=2 film=none,elim,elimT mode=0 arms=n,s,c tag=turned gap=0.1
cst	python qs.py n=4,8,16 'small={"gap":0.1}' wall=cut ang=35 axis=[1,2,3] ds=2 film=elim,elimT mode=1 arms=n,s,c tag=turned gap=0.1
co2	python qs.py n=4,8,16 'small={"gap":0.1}' wall=cut o=0.71 ds=2 film=none,elimT mode=1 arms=n,s,c tag=place2 gap=0.1
cg2	python qs.py n=4,8,16 'small={"gap":0.01}' wall=cut ds=2 film=none,elim,elimT mode=1 arms=n,s,c tag=thin gap=0.01
cg2p	python qs.py n=4,8,16 'small={"gap":0.01}' wall=cut ds=2 film=none,elim,elimT mode=0 arms=n,s,c tag=thin gap=0.01
ctwo	python qs.py n=4,8,16 'small={"gap":0.1,"two":1}' wall=cut ds=2 film=none,elim,elimT mode=1 arms=n,s,c tag=two gap=0.1
cw3	python qs.py n=4,8,16 'small={"gap":0.1}' wall=cut ds=2 w=3 ws=3 film=none,elimT mode=1 arms=n,s,c tag=small gap=0.1
cd5	python qs.py n=4,8,16 'small={"gap":0.1}' wall=cut ds=5 film=none,elimT mode=1 arms=s,c tag=small gap=0.1
cm	python qs.py n=4,8,16 'small={"gap":0.1}' wall=cut ds=2 mass=100 film=none,elimT mode=1 arms=n,s,c tag=dense gap=0.1
cm4	python qs.py n=4,8,16 'small={"gap":0.1}' wall=cut ds=2 mass=10000 film=none,elimT mode=1 arms=n,s,c tag=dense gap=0.1
