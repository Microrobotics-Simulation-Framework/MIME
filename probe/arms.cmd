gen-c16	python qs.py n=16 ang=35 axis=[1,2,3] ds=3 w=3 ws=3 arms=c tag=box
gen-c24	python qs.py n=24 ang=35 axis=[1,2,3] ds=3 w=3 ws=3 arms=c tag=box
gen-2	python qs.py n=16,24 ang=35 axis=[1,2,3] ds=3 w=2 ws=2 arms=s,c tag=box
pt3	python qs.py n=16 'small={"gap":0.1}' gap=0.1 ang=35 axis=[1,2,3] ds=3 w=3 ws=3 film=none,elim mode=0 arms=s,c tag=small3
gen2-3	python qs.py n=8,12,16 ang=50 axis=[2,1,5] ds=3 w=3 ws=3 arms=s,c tag=box
tw3	python qs.py n=8,16 'small={"gap":0.1,"two":1}' gap=0.1 ds=3 w=3 ws=3 film=elim mode=0 arms=s,c tag=two3
