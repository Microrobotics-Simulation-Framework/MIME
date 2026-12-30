l1	python -W ignore sc.py ball,box,ball-soft,block-soft,box-tilt,ball-100,box-100,turn-100,ball-1000,box-1000,turn-1000,floor-level,floor-tilt,floor-soft,floor-ball,pair cell=1 lift=10 out=out.jsonl
l2	python -W ignore sc.py ball,box,ball-soft,block-soft,box-tilt,ball-100,box-100,turn-100,ball-1000,box-1000,turn-1000,floor-level,floor-tilt,floor-soft,floor-ball,pair cell=1 lift=.1 out=out.jsonl
l3	python -W ignore sc.py rounds-1e-2,rounds-1e-4,rounds-1e-5,rounds-rigid-1e-5,flats-1e-3,end,corners,rounds3,end cell=1 lift=10 out=out.jsonl
l4	python -W ignore sc.py rounds-1e-2,rounds-1e-4,rounds-1e-5,rounds-rigid-1e-5,flats-1e-3,end,corners,rounds3,end cell=1 lift=.1 out=out.jsonl
l5	python -W ignore sc.py sheet,sheet-dense,swim,swim-thin,hairpin,hairpin-stiff,round,notch,law-fibre,law-pores,law-skin,squeeze-soft,squeeze-mid,squeeze-halves,joined,joined-dense cell=1 lift=10 out=out.jsonl
l6	python -W ignore sc.py sheet,sheet-dense,swim,swim-thin,hairpin,hairpin-stiff,round,notch,law-fibre,law-pores,law-skin,squeeze-soft,squeeze-mid,squeeze-halves,joined,joined-dense cell=1 lift=.1 out=out.jsonl
l7	python -W ignore sc.py slot,post cell=1 lift=10 out=out.jsonl
l8	python -W ignore sc.py slot,post cell=1 lift=.1 out=out.jsonl
w67	python -W ignore sc.py swim,swim-thin,swim-1,swim-2 cell=1 own=.67 out=out.jsonl
w5	python -W ignore sc.py swim,swim-thin,swim-1,swim-2 cell=1 own=.5 out=out.jsonl
ww	python -W ignore sc.py ball-wide,box-wide,box-tilt-wide,far,ball-100-wide,box-100-wide,turn-100-wide cell=1/.5 out=out.jsonl
a0	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined,hairpin cell=1 l1=.125 out=out.jsonl
a1	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined,hairpin cell=1 l1=.5 out=out.jsonl
a2	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined,hairpin cell=1 circ=1e9 out=out.jsonl
a3	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined,hairpin cell=1 circ=1 out=out.jsonl
a4	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined,hairpin cell=1 lift=0 out=out.jsonl
a5	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined,hairpin cell=1 W=1 out=out.jsonl
a6	python -W ignore sc.py ball,box,box-100,turn-100,sheet,round,rounds-1e-2,floor-tilt,law-fibre,joined,hairpin cell=1 W=3 out=out.jsonl
