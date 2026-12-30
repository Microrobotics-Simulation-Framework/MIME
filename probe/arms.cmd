j0	python -W ignore score8.py joi8.py scenes/joined.json out=res.jsonl
j1	python -W ignore score8.py joi8.py scenes/joined-dense.json out=res.jsonl
j2	python -W ignore score8.py joi8.py scenes/round-thin.json out=res.jsonl
a0	python -W ignore score8.py joi8.py scenes/sheet.json out=res.jsonl
a1	python -W ignore score8.py joi8.py scenes/sheet-dense.json out=res.jsonl
j3	python -W ignore score8.py joi8.py scenes/box-1000.json out=res.jsonl
j4	python -W ignore score8.py joi8.py scenes/turn-1000.json out=res.jsonl
j5	python -W ignore score8.py joi8.py scenes/box-100.json scenes/turn-100.json scenes/ball-100.json out=res.jsonl
q0	python -W ignore score8.py joi8.py scenes/squeeze-halves.json out=res.jsonl inner=1
