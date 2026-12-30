b0	python -W ignore sc.py ball,box,ball-soft,box-tilt,ball-100,ball-1000,floor-level,floor-tilt,floor-ball,corners cell=1/.5 c=1 stop=0 out=out.jsonl
b1	python -W ignore sc.py box-100,turn-100,box-1000,turn-1000 cell=1/.5 c=1 stop=0 out=out.jsonl
b2	python -W ignore sc.py block-soft,floor-soft,pair,rounds-1e-2,rounds-1e-4 cell=1/.5 c=1 stop=0 out=out.jsonl
b3	python -W ignore sc.py rounds-1e-5,rounds-rigid-1e-5,flats-1e-3,end,rounds3 cell=1/.5 c=1 stop=0 out=out.jsonl
b4	python -W ignore sc.py sheet,swim cell=1/.5 c=1 stop=0 out=out.jsonl
b5	python -W ignore sc.py sheet-dense cell=1/.5 c=1 stop=0 out=out.jsonl
