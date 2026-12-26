bh0	python qs2.py n=8,12,16,24 kinds=0 wall=harm ds=0 prof=1 arms=n,c tag=prof
sh0	python qs2.py n=4,8,16 'small={"gap":0.1}' gap=0.1 kinds=0 wall=harm ds=0 prof=1 arms=n,c tag=prof
bc0	python qs2.py n=8,12,16,24 kinds=0 wall=cut ds=0 prof=1 arms=n,c tag=prof
sc0	python qs2.py n=4,8,16 'small={"gap":0.1}' gap=0.1 kinds=0 wall=cut ds=0 prof=1 arms=n,c tag=prof
bh8	python qs2.py n=8,12,16 kinds=8 wall=harm ds=0 prof=1 arms=n,c tag=prof
sh8	python qs2.py n=4,8,16 'small={"gap":0.1}' gap=0.1 kinds=8 wall=harm ds=0 prof=1 arms=n,c tag=prof
bc8	python qs2.py n=8,12,16 kinds=8 wall=cut ds=0 prof=1 arms=n,c tag=prof
sc8	python qs2.py n=4,8,16 'small={"gap":0.1}' gap=0.1 kinds=8 wall=cut ds=0 prof=1 arms=n,c tag=prof
bh1	python qs2.py n=8,12,16 kinds=1 wall=harm ds=0 prof=1 arms=n,c tag=prof
sh1	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=1 wall=harm ds=0 prof=1 arms=n,c tag=prof
bc1	python qs2.py n=8,12,16 kinds=1 wall=cut ds=0 prof=1 arms=n,c tag=prof
sc1	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=1 wall=cut ds=0 prof=1 arms=n,c tag=prof
bh4	python qs2.py n=6,8 kinds=4 wall=harm ds=0 prof=1 arms=n,c tag=prof
sh4	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=4 wall=harm ds=0 prof=1 arms=n,c tag=prof
bc4	python qs2.py n=6,8 kinds=4 wall=cut ds=0 prof=1 arms=n,c tag=prof
sc4	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=4 wall=cut ds=0 prof=1 arms=n,c tag=prof
sh2	python qs2.py n=4,8,16 'small={"gap":0.1}' gap=0.1 kinds=2 wall=harm ds=0 prof=1 arms=n,c tag=prof
sc2	python qs2.py n=4,8,16 'small={"gap":0.1}' gap=0.1 kinds=2 wall=cut ds=0 prof=1 arms=n,c tag=prof
sh7	python qs2.py n=4 'small={"gap":0.1}' gap=0.1 kinds=7 wall=harm ds=0 prof=1 arms=n,c tag=prof
sc7	python qs2.py n=4 'small={"gap":0.1}' gap=0.1 kinds=7 wall=cut ds=0 prof=1 arms=n,c tag=prof
w0	python qs2.py n=8,12,16 kinds=0 ds=0 prof=1 w=3 arms=n,c tag=prof
w8	python qs2.py n=8,12 kinds=8 ds=0 prof=1 w=3 arms=n,c tag=prof
w1	python qs2.py n=8,12 kinds=1 ds=0 prof=1 w=3 arms=n,c tag=prof
t0	python qs2.py n=8,12,16 kinds=0 ds=0 prof=1 w=3 ang=45 arms=n,c tag=prof
t8	python qs2.py n=8,12 kinds=8 ds=0 prof=1 w=3 ang=45 arms=n,c tag=prof
