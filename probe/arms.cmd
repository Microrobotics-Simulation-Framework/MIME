f0	python -W ignore bench.py lat ball-100,ball-1000,box-100,box-1000,turn-100,turn-1000 cell=1/.5 W=2 wb=1 | tee out.txt
f1	python -W ignore score8.py latf.py scenes/ball.json scenes/box.json scenes/floor-level.json scenes/floor-tilt.json scenes/floor-ball.json scenes/pair.json cell=1/.5 W=2 wb=0 out=out.txt
f2	python -W ignore score8.py latf.py scenes/ball.json scenes/box.json scenes/floor-level.json scenes/floor-tilt.json scenes/floor-ball.json scenes/pair.json cell=1/.5 W=2 wb=1 out=out.txt
f3	python -W ignore score8.py latf.py scenes/floor-soft.json scenes/rounds-rigid-1e-5.json scenes/flats-1e-3.json cell=1 W=2 wb=0 out=out.txt
f4	python -W ignore score8.py latf.py scenes/floor-soft.json scenes/rounds-rigid-1e-5.json scenes/flats-1e-3.json cell=1 W=2 wb=1 out=out.txt
