hj	python -W ignore score8.py joi/joi8.py scenes/ball-thin4.json scenes/box-thin4.json scenes/turn-thin4.json scenes/turn-thin16.json scenes/box-thin16.json cell=1 out=res.jsonl
hs1	python -W ignore score8.py str/form.py scenes/ball-thin4.json scenes/turn-thin4.json cell=1 out=res.jsonl
hs2	timeout 3400 python -W ignore score8.py str/form.py scenes/turn-thin16.json cell=1 out=res.jsonl
