m0	python -W ignore slot.py solve out.jsonl 1794046480 0 8 f=1,rf=5,marks=0
m8	python -W ignore slot.py solve out.jsonl 1794046480 8 16 f=1,rf=5,marks=0
m16	python -W ignore slot.py solve out.jsonl 1794046480 16 24 f=1,rf=5,marks=0
l	python -W ignore slot.py lift out.jsonl 1794046480 9/15/19/23 f=1
k32	python -W ignore look.py out.jsonl rf=3,marks=2 shape:L:100 shape:rotor:1e3 fork:.02:1e4 fork:.05:1e4:.3
k30	python -W ignore look.py out.jsonl rf=3,marks=0 shape:L:100 shape:rotor:1e3 fork:.02:1e4 fork:.05:1e4:.3
k52	python -W ignore look.py out.jsonl rf=5,marks=2 shape:L:100 shape:rotor:1e3 fork:.02:1e4 fork:.05:1e4:.3
k50	python -W ignore look.py out.jsonl rf=5,marks=0 shape:L:100 shape:rotor:1e3 fork:.02:1e4 fork:.05:1e4:.3
