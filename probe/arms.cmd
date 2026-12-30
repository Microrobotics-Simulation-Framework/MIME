w0	python -W ignore score8.py joi8.py scenes/box-1000.json scenes/turn-1000.json scenes/flats-1e-3.json scenes/floor-level.json scenes/rounds-1e-4.json scenes/box.json scenes/ball-1000.json scenes/corners.json scenes/end.json out=res.jsonl wlad=0
w1	python -W ignore score8.py joi8.py scenes/joined.json scenes/post.json scenes/round.json out=res.jsonl wlad=0
w2	python -W ignore score8.py joi8.py scenes/box-100.json scenes/turn-100.json scenes/box.json scenes/floor-tilt.json out=res.jsonl wlad=0 cell=.5
j0	python -W ignore score8.py joi8.py scenes/joined.json out=res.jsonl
j1	python -W ignore score8.py joi8.py scenes/joined-dense.json out=res.jsonl
