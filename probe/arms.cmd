t0	python -W ignore ref8.py scenes/tiny-L.json scenes/tiny-L-soft.json scenes/tiny-weld.json scenes/tiny-near.json scenes/cluster.json && python -W ignore score8.py form.py scenes/tiny-L.json scenes/tiny-L-soft.json scenes/tiny-weld.json scenes/tiny-near.json scenes/cluster.json cell=1/.5 out=out.jsonl
t1	python -W ignore score8.py form.py scenes/slot-1.json scenes/soft-160.json scenes/rig-160.json scenes/tip-1e-5.json cell=.25 out=out.jsonl
t2	python -W ignore score8.py form.py scenes/pw3.json scenes/pt0.json scenes/claw-.002.json cell=.25 out=out.jsonl
t3	python -W ignore score8.py form.py scenes/slot-1.json scenes/pw3.json scenes/soft-160.json scenes/rig-160.json scenes/tip-1e-5.json cell=.5 ng=16 out=out.jsonl
