w1	python -W ignore sc.py ball-wide,box-wide,box-tilt-wide,far,ball-100-wide cell=1/.5 out=out.jsonl
w2	python -W ignore sc.py box-100-wide,turn-100-wide cell=1/.5 out=out.jsonl
w3	python -W ignore sc.py ball-wide,box-wide,box-tilt-wide,far,ball-100-wide,box-100-wide,turn-100-wide cell=1 W=1000 thin=0 out=out.jsonl
w4	python -W ignore sc.py ball,box,box-tilt,floor-level,floor-ball,ball-100,box-100,turn-100 cell=1/.5 W=1000 thin=0 out=out.jsonl
sw	python -W ignore sc.py swim,swim-thin,swim-1,swim-2 cell=1 own=.67 out=out.jsonl && python -W ignore sc.py swim,swim-thin,swim-1,swim-2 cell=1 own=.5 out=out.jsonl
p1	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined cell=1 lays=0 out=out.jsonl
p2	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined cell=1 l1=.125 out=out.jsonl
p3	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined cell=1 l1=.5 out=out.jsonl
p4	python -W ignore sc.py ball,box,ball-100,box-100,turn-100,ball-1000,sheet-dense,joined-dense,floor-level cell=1 thin=0 out=out.jsonl
p5	python -W ignore sc.py box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined,corners,squeeze-soft cell=1 bend=0 wall=1e-9 out=out.jsonl
p6	python -W ignore sc.py round,notch,hairpin cell=1 slot=3 out=out.jsonl && python -W ignore sc.py round,notch,hairpin cell=1 slot=6 out=out.jsonl
p7	python -W ignore sc.py round,notch,hairpin cell=1 slot=1e-9 out=out.jsonl
p8	python -W ignore sc.py post,corners,rounds3,pair cell=1 gap=0 out=out.jsonl
p9	python -W ignore sc.py post,corners,rounds3,pair cell=1 gap=1 out=out.jsonl && python -W ignore sc.py corners,rounds3,pair cell=1 gap=4 out=out.jsonl
q1	python -W ignore sc.py ball,box,box-100,turn-100,floor-tilt,sheet,rounds-1e-2 cell=1 W=1 out=out.jsonl && python -W ignore sc.py ball,box,box-100,turn-100,floor-tilt,sheet,rounds-1e-2 cell=1 W=3 out=out.jsonl
q2	python -W ignore sc.py ball,box,sheet,round,flats-1e-3,rounds-1e-2,corners,pair,joined,squeeze-soft cell=1 lift=0 out=out.jsonl
