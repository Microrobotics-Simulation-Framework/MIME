g0	python -W ignore bench.py lat ball,box,ball-100,box-1000 cell=1/.5 wk=4 W=1/2/3 | tee out.txt
g1	python -W ignore bench.py str ball,box,ball-100 cell=1/.5 depth=5 wk=4 w=1/2/3 | tee out.txt
g2	python -W ignore bench.py str box-1000 cell=1/.5 depth=5 wk=4 w=1/2/3 | tee out.txt
h0	python -W ignore mk.py both 100 .07 && python -W ignore bench.py lean both-100-.07 map=1 | tee out.txt; python -W ignore mk.py both 100 .02 && python -W ignore bench.py lean both-100-.02 map=1 | tee -a out.txt
h1	python -W ignore mk.py both 1000 .02 && python -W ignore bench.py lean both-1000-.02 map=1 | tee out.txt
i0	python -W ignore bench.py lat box-100,box-1000 cell=1/.5 W=2 wk=4 map=1 | tee out.txt
i1	python -W ignore bench.py lat box-100,box-1000,turn-100 cell=1/.5 W=2 wk=4 lays=1/2 | tee out.txt
i2	python -W ignore bench.py lat box-100,box-1000,turn-100 cell=1/.5 W=2 wk=4 hb=.25 | tee out.txt
i3	python -W ignore bench.py str box-100,box-1000,turn-100 cell=1/.5 w=2 depth=5 wk=4 lay=0/3 | tee out.txt
i4	python -W ignore bench.py lean box-100,box-1000,turn-100 cell=.5 nk=1/3 | tee out.txt
