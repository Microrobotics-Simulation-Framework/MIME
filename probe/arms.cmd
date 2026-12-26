sh0	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=0 wall=harm ds=3 film=none arms=n,s,c tag=kinds
bh0	python qs2.py n=8,12,16 kinds=0 wall=harm ds=3 arms=n,s,c tag=kindsbox
sh1	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=1 wall=harm ds=3 film=none arms=n,s,c tag=kinds
bh1	python qs2.py n=8,12,16 kinds=1 wall=harm ds=3 arms=n,s,c tag=kindsbox
sh2	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=2 wall=harm ds=3 film=none arms=n,s,c tag=kinds
sh4	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=4 wall=harm ds=3 film=none arms=n,s,c tag=kinds
bh4	python qs2.py n=6,8,12 kinds=4 wall=harm ds=3 arms=n,s,c tag=kindsbox
sh8	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=8 wall=harm ds=3 film=none arms=n,s,c tag=kinds
sh3	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=3 wall=harm ds=3 film=none arms=n,s,c tag=kinds
sh5	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=5 wall=harm ds=3 film=none arms=n,s,c tag=kinds
sh7	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=7 wall=harm ds=3 film=none arms=n,s,c tag=kinds
fh0	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=0 wall=harm ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
fh1	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=1 wall=harm ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
fh2	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=2 wall=harm ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
fh4	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=4 wall=harm ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
fh7	python qs2.py n=4 'small={"gap":0.1}' gap=0.1 kinds=7 wall=harm ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
wh1	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=1 wall=harm ds=3 w=3 ws=3 film=none arms=n,s tag=kinds
wh8	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=8 wall=harm ds=3 w=3 ws=3 film=none arms=n,s tag=kinds
wh4	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=4 wall=harm ds=3 w=3 ws=3 film=none arms=n,s tag=kinds
wh7	python qs2.py n=4 'small={"gap":0.1}' gap=0.1 kinds=7 wall=harm ds=3 w=3 ws=3 film=none arms=n,s tag=kinds
sc0	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=0 wall=cut ds=3 film=none arms=n,s,c tag=kinds
bc0	python qs2.py n=8,12,16 kinds=0 wall=cut ds=3 arms=n,s,c tag=kindsbox
sc1	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=1 wall=cut ds=3 film=none arms=n,s,c tag=kinds
bc1	python qs2.py n=8,12,16 kinds=1 wall=cut ds=3 arms=n,s,c tag=kindsbox
sc2	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=2 wall=cut ds=3 film=none arms=n,s,c tag=kinds
sc4	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=4 wall=cut ds=3 film=none arms=n,s,c tag=kinds
bc4	python qs2.py n=6,8,12 kinds=4 wall=cut ds=3 arms=n,s,c tag=kindsbox
sc8	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=8 wall=cut ds=3 film=none arms=n,s,c tag=kinds
sc3	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=3 wall=cut ds=3 film=none arms=n,s,c tag=kinds
sc5	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=5 wall=cut ds=3 film=none arms=n,s,c tag=kinds
sc7	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=7 wall=cut ds=3 film=none arms=n,s,c tag=kinds
fc0	python qs2.py n=4,8,12,16 'small={"gap":0.1}' gap=0.1 kinds=0 wall=cut ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
fc1	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=1 wall=cut ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
fc2	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=2 wall=cut ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
fc4	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=4 wall=cut ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
fc7	python qs2.py n=4 'small={"gap":0.1}' gap=0.1 kinds=7 wall=cut ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
wc1	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=1 wall=cut ds=3 w=3 ws=3 film=none arms=n,s tag=kinds
wc8	python qs2.py n=4,8,12 'small={"gap":0.1}' gap=0.1 kinds=8 wall=cut ds=3 w=3 ws=3 film=none arms=n,s tag=kinds
wc4	python qs2.py n=4,8 'small={"gap":0.1}' gap=0.1 kinds=4 wall=cut ds=3 w=3 ws=3 film=none arms=n,s tag=kinds
wc7	python qs2.py n=4 'small={"gap":0.1}' gap=0.1 kinds=7 wall=cut ds=3 w=3 ws=3 film=none arms=n,s tag=kinds
