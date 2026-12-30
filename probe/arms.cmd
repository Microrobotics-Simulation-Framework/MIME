a00	python -W ignore score8.py joi8.py scenes/ball.json scenes/ball-soft.json scenes/box.json scenes/box-tilt.json scenes/block-soft.json scenes/floor-level.json scenes/floor-soft.json scenes/floor-tilt.json scenes/floor-ball.json scenes/pair.json scenes/corners.json scenes/end.json scenes/rounds3.json out=res.jsonl
a01	python -W ignore score8.py joi8.py scenes/box-100.json scenes/turn-100.json scenes/ball-100.json scenes/box-1000.json scenes/turn-1000.json scenes/ball-1000.json out=res.jsonl
a02	python -W ignore score8.py joi8.py scenes/sheet.json scenes/hairpin.json out=res.jsonl
a03	python -W ignore score8.py joi8.py scenes/sheet-dense.json out=res.jsonl
a04	python -W ignore score8.py joi8.py scenes/hairpin-stiff.json scenes/joined.json out=res.jsonl
a05	python -W ignore score8.py joi8.py scenes/joined-dense.json scenes/slot.json out=res.jsonl
a06	python -W ignore score8.py joi8.py scenes/slot-thin.json scenes/round.json scenes/round-thin.json scenes/notch.json out=res.jsonl
a07	python -W ignore score8.py joi8.py scenes/law-fibre.json scenes/law-pores.json scenes/law-skin.json scenes/squeeze-mid.json scenes/squeeze-soft.json scenes/squeeze-halves.json out=res.jsonl
a08	python -W ignore score8.py joi8.py scenes/rounds-1e-2.json scenes/rounds-1e-4.json scenes/rounds-1e-5.json scenes/flats-1e-3.json scenes/rounds-rigid-1e-5.json scenes/flats-1e-4.json scenes/post.json scenes/three.json out=res.jsonl
a09	python -W ignore score8.py joi8.py scenes/three-soft.json out=res.jsonl
a10	python -W ignore score8.py joi8.py scenes/swim.json out=res.jsonl
a11	python -W ignore score8.py joi8.py scenes/swim-thin.json out=res.jsonl
l0	python -W ignore score8.py joi8.py scenes/post.json scenes/rounds-1e-5.json scenes/slot.json scenes/joined.json scenes/box-1000.json out=res.jsonl lift=10
l1	python -W ignore score8.py joi8.py scenes/post.json scenes/rounds-1e-5.json scenes/slot.json scenes/joined.json scenes/box-1000.json out=res.jsonl lift=.1
