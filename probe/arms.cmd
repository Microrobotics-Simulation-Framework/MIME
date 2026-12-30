s0	python -W ignore score8.py str/form.py scenes/ell.json scenes/plus.json scenes/stair.json scenes/tee.json scenes/ell-stiff.json scenes/ell-dense.json scenes/ell-squeeze.json scenes/ell-skin.json scenes/plus-soft.json cell=1/.5 out=str.jsonl
j0	python -W ignore score8.py joi/joi8.py scenes/ell.json scenes/plus.json cell=1/.5 out=joi.jsonl
j1	python -W ignore score8.py joi/joi8.py scenes/stair.json scenes/tee.json scenes/ell-squeeze.json cell=1/.5 out=joi.jsonl
