w0	python -W ignore mk.py wide 100 && python -W ignore bench.py lat wide-100 W=2 wk=0/4 map=1 | tee out.txt; python -W ignore bench.py lat wide-100 W=1 wk=0/4 | tee -a out.txt; python -W ignore bench.py str wide-100 w=2 depth=5 wk=0/4 | tee -a out.txt
w1	python -W ignore mk.py wide 1000 && python -W ignore bench.py lat wide-1000 W=2 wk=0/5 map=1 | tee out.txt; python -W ignore bench.py str wide-1000 w=2 depth=5 wk=0/5 | tee -a out.txt
s0	python -W ignore mk.py both 100 .5 && python -W ignore bench.py lat both-100-.5 W=2 wk=0/4 map=1 | tee out.txt
s1	python -W ignore mk.py both 100 .2 && python -W ignore bench.py lat both-100-.2 W=2 wk=0/4 map=1 | tee out.txt
s2	python -W ignore mk.py both 100 .07 && python -W ignore bench.py lat both-100-.07 W=2 wk=0/4 map=1 | tee out.txt
s3	python -W ignore mk.py both 100 .02 && python -W ignore bench.py lat both-100-.02 W=2 wk=0/4 map=1 | tee out.txt
s4	python -W ignore mk.py both 1000 .02 && python -W ignore bench.py lat both-1000-.02 W=2 wk=0/5 map=1 | tee out.txt
