g6h	python -W ignore sc.py post cell=.5 out=out.jsonl
g8h	python -W ignore sc.py slot-thin cell=.5 out=out.jsonl
g9h	python -W ignore sc.py three-soft cell=.5 out=out.jsonl
g10h	python -W ignore sc.py flats-1e-4 cell=.5 out=out.jsonl
g5w	python -W ignore sc.py joined,joined-dense,three cell=1 out=out.jsonl
g7k	python -W ignore sc.py round-thin cell=.5 out=out.jsonl
g9w	python -W ignore sc.py three-soft cell=1 out=out.jsonl
g10w	python -W ignore sc.py flats-1e-4 cell=1 out=out.jsonl
r5	python -W ignore sc.py rounds-1e-5 cell=1/.5 out=out.jsonl
l1	python -W ignore sc.py ball,box,ball-soft,block-soft,box-tilt,ball-100,box-100,turn-100,ball-1000,box-1000,turn-1000,floor-level,floor-tilt,floor-soft,floor-ball,pair cell=1 lift=10 out=out.jsonl
l2	python -W ignore sc.py ball,box,ball-soft,block-soft,box-tilt,ball-100,box-100,turn-100,ball-1000,box-1000,turn-1000,floor-level,floor-tilt,floor-soft,floor-ball,pair cell=1 lift=.1 out=out.jsonl
l3	python -W ignore sc.py rounds-1e-2,rounds-1e-4,rounds-1e-5,rounds-rigid-1e-5,flats-1e-3,end,corners,rounds3,three cell=1 lift=10 out=out.jsonl
l4	python -W ignore sc.py rounds-1e-2,rounds-1e-4,rounds-1e-5,rounds-rigid-1e-5,flats-1e-3,end,corners,rounds3,three cell=1 lift=.1 out=out.jsonl
l5	python -W ignore sc.py sheet,sheet-dense,swim,swim-thin,hairpin,hairpin-stiff,round,notch,law-fibre,law-pores,law-skin,squeeze-soft,squeeze-mid,squeeze-halves,joined,joined-dense cell=1 lift=10 out=out.jsonl
l6	python -W ignore sc.py sheet,sheet-dense,swim,swim-thin,hairpin,hairpin-stiff,round,notch,law-fibre,law-pores,law-skin,squeeze-soft,squeeze-mid,squeeze-halves,joined,joined-dense cell=1 lift=.1 out=out.jsonl
l7	python -W ignore sc.py slot,post cell=1 lift=10 out=out.jsonl
l8	python -W ignore sc.py slot,post cell=1 lift=.1 out=out.jsonl
