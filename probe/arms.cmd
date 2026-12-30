a0	python -W ignore bench.py lean ball-100,ball-1000 drop=none/wall/wlay/wfac/blay | tee out.txt
a1	python -W ignore bench.py lean ball-100,ball-1000 nk=1 drop=none/wall map=1 | tee out.txt
a2	python -W ignore bench.py lean box-100,box-1000 drop=none/wall/blay map=1 | tee out.txt
b0	python -W ignore bench.py str ball-100,ball-1000 w=2 depth=5 wk=0/1/2/3/4/5/6 | tee out.txt
b1	python -W ignore bench.py str box-100,box-1000 w=2 depth=5 wk=0/1/2/3/4/5/6 | tee out.txt
b2	python -W ignore bench.py str turn-100,turn-1000 w=2 depth=5 wk=0/2/4/6 | tee out.txt
b3	python -W ignore bench.py str ball-100,ball-1000,box-100,box-1000 cell=.5 w=2 depth=5 wk=0/3/5 | tee out.txt
b4	python -W ignore bench.py str ball-100,ball-1000 w=2 depth=5 ri=2/4 | tee out.txt
b5	python -W ignore bench.py str ball-100,ball-1000,box-100 w=1 depth=5 wk=0/5 map=1 | tee out.txt
b6	python -W ignore bench.py str box-100,box-1000,ball-1000 w=2 depth=5 wk=0/5 map=1 | tee out.txt
c0	python -W ignore bench.py lat ball-100,ball-1000,box-100,box-1000 W=1 wk=0/3/5 | tee out.txt
c1	python -W ignore bench.py lat ball-100,box-100 W=1 wk=5 map=1 | tee out.txt
c2	python -W ignore bench.py lat ball-100,ball-1000,box-100,box-1000 cell=.5 W=1 wk=0/4 | tee out.txt
c3	python -W ignore bench.py lat ball-100,ball-1000,box-100,box-1000 W=2 wk=0/5 | tee out.txt
d0	python -W ignore bench.py str ball,box w=2 wk=0/5 | tee out.txt
d1	python -W ignore bench.py lat ball,box W=1 wk=0/5 | tee out.txt
