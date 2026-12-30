v0	python -W ignore ref8.py scenes/ve30.json scenes/ve60.json scenes/ve120.json scenes/ve150.json scenes/ve170.json && python -W ignore score8.py form.py scenes/ve30.json scenes/ve60.json scenes/ve120.json scenes/ve150.json scenes/ve170.json cell=1/.5/.25 out=out.jsonl
n0	python -W ignore score8.py form.py scenes/wedge-slot.json scenes/plug.json scenes/slant.json cell=1/.5 out=out.jsonl
n1	python -W ignore score8.py form.py scenes/ring-open.json scenes/meet3.json scenes/stiff-bar.json scenes/stiff-skin.json cell=1/.5 out=out.jsonl
n2	python -W ignore score8.py form.py scenes/meander.json scenes/fold.json cell=1/.5 out=out.jsonl
n3	python -W ignore score8.py form.py scenes/comb.json scenes/crowd.json cell=1/.5 out=out.jsonl
n4	python -W ignore score8.py form.py scenes/slant-block.json scenes/cup.json scenes/unlike.json scenes/big-small.json cell=1/.5 out=out.jsonl
n5	python -W ignore score8.py form.py scenes/sq-near.json scenes/sq-ball.json scenes/sq-slot.json cell=1/.5 out=out.jsonl
n6	python -W ignore score8.py form.py scenes/sheets2.json scenes/wall-corner.json scenes/wall-block.json scenes/grow-soft.json cell=1/.5 out=out.jsonl
n7	python -W ignore score8.py form.py scenes/tip-1e-5.json scenes/tip-1e-4.json scenes/dense-soft-1e4.json scenes/dense-1e4.json scenes/foil.json cell=1/.5 out=out.jsonl
