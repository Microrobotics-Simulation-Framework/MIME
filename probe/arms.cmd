s1	python -W ignore score8.py str/form.py scenes/ball-1000.json scenes/box-1000.json cell=1/.5 out=res.jsonl
s2	python -W ignore score8.py str/form.py scenes/turn-1000.json scenes/end.json cell=1/.5 out=res.jsonl
s3	python -W ignore score8.py str/form.py scenes/rounds-1e-2.json scenes/rounds-1e-4.json scenes/rounds3.json cell=1/.5 out=res.jsonl
s4	python -W ignore score8.py str/form.py scenes/rounds-1e-5.json scenes/rounds-rigid-1e-5.json scenes/flats-1e-3.json cell=1/.5 out=res.jsonl
s5	python -W ignore score8.py str/form.py scenes/flats-1e-4.json cell=1/.5 out=res.jsonl
s6	python -W ignore score8.py str/form.py scenes/ball.json scenes/box.json scenes/box-100.json scenes/ball-1000.json scenes/hairpin.json scenes/rounds-1e-2.json scenes/law-skin.json scenes/squeeze-halves.json cell=1 lift=1/10/.1 out=res.jsonl
