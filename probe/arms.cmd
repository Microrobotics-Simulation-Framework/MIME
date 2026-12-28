h1	python -W ignore step.py h1.npz barsoft 1 .05 30 .5 3
d1	python -W ignore step.py d1.npz barsoft 1 .025 60 1 3
k1	python -W ignore look.py k.jsonl split=0,hb=.5 fork:.02:1e4 && python -W ignore look.py k.jsonl split=0,hb=.25 fork:.02:1e4 && python -W ignore look.py k.jsonl split=0,hb=.125 fork:.02:1e4
k2	python -W ignore look.py k.jsonl split=1,hb=.5 fork:.02:1e4 && python -W ignore look.py k.jsonl split=1,hb=.25 fork:.02:1e4 && python -W ignore look.py k.jsonl split=1,hb=.125 fork:.02:1e4
k3	python -W ignore look.py k.jsonl f=1/.5 shape:rotor:100 shape:rotor:1e4
r1	python -W ignore run.py rotor-1e4,hb=.25 rotor-100,hb=.25
r2	python -W ignore run.py rotor-1e4,cell=.5
