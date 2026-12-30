a0	python -W ignore warn.py law-1,slot-1,ball cell=1/.5 fresh=0 out=out.jsonl && python -W ignore score8.py str/form.py scenes/law-1.json scenes/slot-1.json scenes/law-1-n640.json cell=1/.5 out=str.jsonl
a1	python -W ignore score8.py joi/joi8.py scenes/law-1.json scenes/slot-1.json scenes/law-1-n640.json cell=1/.5 out=joi.jsonl
a2	python -W ignore ref8.py scenes/ell.json scenes/ell-stiff.json scenes/ell-dense.json scenes/ell-skin.json scenes/ell-squeeze.json scenes/tee.json scenes/plus.json scenes/plus-soft.json scenes/stair.json out=refs.jsonl
