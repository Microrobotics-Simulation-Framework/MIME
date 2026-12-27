s8c	python qs2.py n=8,16 'small={"gap":0.1}' gap=0.1 kinds=8 wall=harm ds=3 film=none arms=n,s,c tag=kinds
s8t	python qs2.py n=8,12,16 'small={"gap":0.1}' gap=0.1 kinds=8 tk=1 wall=harm ds=3 film=none arms=n,s,c tag=kinds
b8t	python qs2.py n=8,12,16 kinds=8 tk=1 wall=harm ds=3 arms=n,s,c tag=kindsbox
b8c	python qs2.py n=8,12 kinds=8 wall=harm ds=3 arms=n,s,c tag=kindsbox
s1c	python qs2.py n=8,16 'small={"gap":0.1}' gap=0.1 kinds=1 wall=harm ds=3 film=none arms=n,s,c tag=kinds
s1t	python qs2.py n=8,12,16 'small={"gap":0.1}' gap=0.1 kinds=1 tk=1 wall=harm ds=3 film=none arms=n,s,c tag=kinds
b1t	python qs2.py n=8,12,16 kinds=1 tk=1 wall=harm ds=3 arms=n,s,c tag=kindsbox
b1c	python qs2.py n=8,12 kinds=1 wall=harm ds=3 arms=n,s,c tag=kindsbox
s0	python qs2.py n=8,12,16 'small={"gap":0.1}' gap=0.1 kinds=0 wall=harm ds=3 film=none arms=n,s,c tag=kinds
s2t	python qs2.py n=8,12,16 'small={"gap":0.1}' gap=0.1 kinds=2 tk=1 wall=harm ds=3 film=none arms=n,s,c tag=kinds
s8tf	python qs2.py n=8,12,16 'small={"gap":0.1}' gap=0.1 kinds=8 tk=1 wall=harm ds=3 film=elim mode=3 arms=n,s tag=kindsfilm
s8tw	python qs2.py n=8,12,16 'small={"gap":0.1}' gap=0.1 kinds=8 tk=1 wall=harm ds=3 w=3 ws=3 film=none arms=s,c tag=kinds
