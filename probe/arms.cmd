e0	python -W ignore score8.py joi8.py scenes/three-soft.json out=res.jsonl cell=.5
e1	python -W ignore score8.py joi8.py scenes/sheet-dense.json out=res.jsonl cell=.5
e2	python -W ignore score8.py joi8.py scenes/hairpin-stiff.json out=res.jsonl cell=.5
e3	python -W ignore score8.py joi8.py scenes/rounds-rigid-1e-5.json scenes/swim-thin.json out=res.jsonl own=.67
e4	python -W ignore score8.py joi8.py scenes/swim-thin.json out=res.jsonl own=.5
e5	python -W ignore score8.py joi8.py scenes/three-soft.json scenes/notch.json scenes/flats-1e-4.json scenes/joined-dense.json out=res.jsonl lift=10
e6	python -W ignore score8.py joi8.py scenes/three-soft.json scenes/notch.json scenes/flats-1e-4.json scenes/joined-dense.json out=res.jsonl lift=.1
