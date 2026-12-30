j0	python -W ignore score8.py joi8.py scenes/joined.json out=res.jsonl
j1	python -W ignore score8.py joi8.py scenes/joined-dense.json out=res.jsonl
j2	python -W ignore score8.py joi8.py scenes/round-thin.json out=res.jsonl
j3	python -W ignore score8.py joi8.py scenes/box-1000.json scenes/turn-1000.json out=res.jsonl
j4	python -W ignore score8.py joi8.py scenes/box-100.json scenes/turn-100.json scenes/ball-100.json out=res.jsonl
s0	python -W ignore score8.py joi8.py scenes/swim.json out=res.jsonl own=.67
h0	python -W ignore score8.py joi8.py scenes/ball.json scenes/ball-soft.json scenes/box.json scenes/box-tilt.json out=res.jsonl cell=.5
h1	python -W ignore score8.py joi8.py scenes/block-soft.json scenes/floor-level.json scenes/floor-tilt.json scenes/floor-ball.json out=res.jsonl cell=.5
h2	python -W ignore score8.py joi8.py scenes/floor-soft.json scenes/slot.json out=res.jsonl cell=.5
h3	python -W ignore score8.py joi8.py scenes/notch.json out=res.jsonl cell=.5
h4	python -W ignore score8.py joi8.py scenes/round.json out=res.jsonl cell=.5
h5	python -W ignore score8.py joi8.py scenes/law-fibre.json scenes/law-pores.json scenes/law-skin.json out=res.jsonl cell=.5
h6	python -W ignore score8.py joi8.py scenes/rounds-1e-4.json scenes/rounds-1e-5.json scenes/flats-1e-3.json out=res.jsonl cell=.5
h7	python -W ignore score8.py joi8.py scenes/post.json out=res.jsonl cell=.5
h8	python -W ignore score8.py joi8.py scenes/ball-1000.json scenes/ball-100.json scenes/box-100.json scenes/turn-100.json out=res.jsonl cell=.5
h9	python -W ignore score8.py joi8.py scenes/squeeze-mid.json scenes/squeeze-soft.json scenes/squeeze-halves.json out=res.jsonl cell=.5
