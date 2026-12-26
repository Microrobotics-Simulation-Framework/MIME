c2	python qs.py n=6,9,12 ds=2 ws=3 tag=chk
c2b	python qs.py n=6,9,12,16 ds=2 ws=2 arms=s tag=chk
c5	python qs.py n=6,9,12 ds=5 ws=3 arms=s tag=chk
f1	python qs.py n=4,8 small={"gap":0.1} ds=2 film=none,elim,elimT mode=0 tag=film
f2	python qs.py n=4,8 small={"gap":0.1} ds=2 film=joint,elim,elimT mode=2 tag=film
big	python qs.py n=24 ds=2 ws=2 ang=35 axis=[1,2,3] tag=box
