e0	python -W ignore bench.py lat ball-100,ball-1000,box-100,box-1000,turn-100,turn-1000 W=2 wb=1 | tee out.txt
e1	python -W ignore bench.py lat ball-100,ball-1000,box-100,box-1000 cell=.5 W=1 wb=0/1 | tee out.txt
e2	python -W ignore bench.py lat ball-100,box-1000 W=2 wb=1 map=1 | tee out.txt
e3	python -W ignore bench.py lat ball-100,ball-1000,box-100,box-1000 W=1.5 wb=0/1 | tee out.txt
e4	for w in 0 1; do python -W ignore score8.py latf.py scenes/ball.json scenes/box.json scenes/floor-level.json scenes/floor-tilt.json scenes/floor-soft.json scenes/floor-ball.json scenes/pair.json scenes/rounds-rigid-1e-5.json scenes/flats-1e-3.json cell=1/.5 W=2 wb=$w | tee -a out.txt; done
e5	python -W ignore bench.py lean box-100,box-1000,turn-100,turn-1000 nk=1 drop=none/wall | tee out.txt
