f0	python -W ignore ref8.py scenes/rounds-rigid-1e-5.json scenes/flats-1e-5.json
y0	python -W ignore lean8.py ball-100,ball-1000 .5
y1	python -W ignore lean8.py box-100,box-1000 1/.5
y2	python -W ignore lean8.py turn-100,turn-1000,dense-1,dense-2 1/.5
h0	python -W ignore hold8.py ball-100,box-100,turn-100
h1	python -W ignore hold8.py ball-1000
h2	python -W ignore hold8.py box-1000
h3	python -W ignore hold8.py turn-1000
