j0	python -W ignore mk.py both 100 .07 && python -W ignore bench.py lean both-100-.07 offy=.21/.46/.71 map=1 | tee out.txt; python -W ignore bench.py lat both-100-.07 W=2 wk=4 offy=.21/.46/.71 map=1 | tee -a out.txt
j1	python -W ignore bench.py str box-100,box-1000,turn-100 cell=1/.5 w=2 depth=5 wk=4 turn=0 lay=0/3 | tee out.txt
