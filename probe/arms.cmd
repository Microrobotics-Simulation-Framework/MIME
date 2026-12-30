w1	python -W ignore score8.py joi8.py scenes/ball.json scenes/ball-soft.json scenes/box.json scenes/box-tilt.json scenes/block-soft.json scenes/floor-level.json scenes/floor-soft.json scenes/floor-tilt.json scenes/floor-ball.json scenes/pair.json scenes/corners.json scenes/end.json scenes/rounds3.json scenes/ball-100.json scenes/ball-1000.json scenes/box-100.json scenes/box-1000.json scenes/turn-100.json scenes/turn-1000.json out=res.jsonl
w2	python -W ignore score8.py joi8.py scenes/sheet.json out=res.jsonl
w3	python -W ignore score8.py joi8.py scenes/joined.json scenes/slot.json scenes/hairpin.json out=res.jsonl
w4	python -W ignore score8.py joi8.py scenes/sheet-dense.json out=res.jsonl
w5	python -W ignore score8.py joi8.py scenes/hairpin-stiff.json out=res.jsonl
w6	python -W ignore score8.py joi8.py scenes/slot-thin.json scenes/round.json scenes/round-thin.json scenes/notch.json scenes/joined-dense.json out=res.jsonl
w7	python -W ignore score8.py joi8.py scenes/law-fibre.json scenes/law-pores.json scenes/law-skin.json scenes/squeeze-mid.json scenes/squeeze-soft.json scenes/squeeze-halves.json scenes/rounds-1e-2.json scenes/rounds-1e-4.json scenes/rounds-1e-5.json scenes/flats-1e-3.json scenes/rounds-rigid-1e-5.json scenes/flats-1e-4.json scenes/post.json scenes/three.json scenes/three-soft.json out=res.jsonl
w8	python -W ignore score8.py joi8.py scenes/swim-thin.json scenes/swim.json out=res.jsonl
h1	python -W ignore score8.py joi8.py scenes/ball.json scenes/ball-soft.json scenes/box.json scenes/box-tilt.json scenes/block-soft.json scenes/floor-level.json scenes/floor-soft.json scenes/floor-tilt.json scenes/floor-ball.json scenes/ball-100.json scenes/ball-1000.json scenes/box-100.json scenes/box-1000.json scenes/turn-100.json scenes/turn-1000.json scenes/law-fibre.json scenes/law-pores.json scenes/law-skin.json scenes/squeeze-mid.json scenes/squeeze-soft.json scenes/squeeze-halves.json out=res.jsonl cell=.5
h2	python -W ignore score8.py joi8.py scenes/pair.json scenes/corners.json scenes/end.json scenes/rounds3.json out=res.jsonl cell=.5
h3	python -W ignore score8.py joi8.py scenes/slot.json scenes/slot-thin.json scenes/notch.json out=res.jsonl cell=.5
h4	python -W ignore score8.py joi8.py scenes/round.json scenes/round-thin.json out=res.jsonl cell=.5
h5	python -W ignore score8.py joi8.py scenes/joined.json scenes/joined-dense.json out=res.jsonl cell=.5
h6	python -W ignore score8.py joi8.py scenes/rounds-1e-2.json scenes/rounds-1e-4.json scenes/rounds-1e-5.json scenes/flats-1e-3.json scenes/rounds-rigid-1e-5.json scenes/flats-1e-4.json scenes/post.json scenes/three.json out=res.jsonl cell=.5
h7	python -W ignore score8.py joi8.py scenes/three-soft.json out=res.jsonl cell=.5
h8	python -W ignore score8.py joi8.py scenes/hairpin.json out=res.jsonl cell=.5
h9	python -W ignore score8.py joi8.py scenes/hairpin-stiff.json out=res.jsonl cell=.5
hA	python -W ignore score8.py joi8.py scenes/sheet.json out=res.jsonl cell=.5
hB	python -W ignore score8.py joi8.py scenes/sheet-dense.json out=res.jsonl cell=.5
