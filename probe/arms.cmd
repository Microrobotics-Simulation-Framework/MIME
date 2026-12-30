b0	FORM=form1b python -W ignore warn.py ball,box,ball-soft,box-tilt,floor-level,floor-tilt,floor-ball,law-fibre,law-pores,law-skin,squeeze-soft,squeeze-mid,squeeze-halves,joined,pair,corners,disc-1,disc-2,box-1,box-2 cell=1/.5 fresh=1 out=out.jsonl
b1	FORM=form1b python -W ignore warn.py floor-1,floor-2,law-1,law-2,squeeze-1,squeeze-2,joined-1,joined-2,pair-1,ball-100,ball-1000,dense-2,joined-dense cell=1/.5 fresh=1 out=out.jsonl
b2	FORM=form1b python -W ignore warn.py box-100,turn-100,box-1000,turn-1000,dense-1 cell=1/.5 fresh=1 out=out.jsonl
b3	FORM=form1b python -W ignore warn.py block-soft,floor-soft,sheet,swim,swim-thin,sheet-1 cell=1/.5 fresh=1 out=out.jsonl
b4	FORM=form1b python -W ignore warn.py sheet-dense,swim-1,swim-2,sheet-2 cell=1/.5 fresh=1 out=out.jsonl
b5	FORM=form1b python -W ignore warn.py rounds-1e-2,rounds-1e-4,rounds-1e-5,rounds-rigid-1e-5,rounds3,end cell=1/.5 fresh=1 out=out.jsonl
b6	FORM=form1b python -W ignore warn.py film-3,film-4,film-5,film-6,flats-1e-3,post cell=1/.5 fresh=1 out=out.jsonl
b7	FORM=form1b python -W ignore warn.py three,film-1,pair-2,film-2 cell=1/.5 fresh=1 out=out.jsonl
b8	FORM=form1b python -W ignore warn.py hairpin,hairpin-stiff,hairpin-2,hairpin-1 cell=1/.5 fresh=1 out=out.jsonl
b9	FORM=form1b python -W ignore warn.py slot-1,round,notch cell=1/.5 fresh=1 out=out.jsonl
c0	FORM=form1b python -W ignore sc_lab.py slot-2,round-1,round-2,notch-1,notch-2 cell=1/.5 out=out.jsonl && FORM=form1b python -W ignore warn.py slot-2,round-1,notch-1 cell=1 fresh=1 out=out.jsonl
c1	FORM=form1b python -W ignore sc_lab.py slot,round-thin cell=1/.5 out=out.jsonl
c2	FORM=form1b python -W ignore sc_lab.py slot-thin cell=1/.5 out=out.jsonl
c3	FORM=form1b python -W ignore sc_lab.py three-soft,flats-1e-4 cell=1/.5 out=out.jsonl
m0	python -W ignore ref8.py scenes/ell.json scenes/ell-stiff.json scenes/ell-dense.json scenes/ell-skin.json scenes/ell-squeeze.json scenes/tee.json scenes/plus.json scenes/plus-soft.json scenes/stair.json && FORM=form python -W ignore sc_lab.py ell,ell-stiff,ell-dense,ell-skin,ell-squeeze,tee,plus,plus-soft,stair cell=1/.5 out=out.jsonl && FORM=form1b python -W ignore warn.py ell,ell-stiff,ell-skin,ell-squeeze,tee,plus,plus-soft,stair,ell-dense cell=1/.5 fresh=1 out=out.jsonl
p0	python -W ignore gen8.py slot 3 slot 4 slot 5 slot 6 slot 7 && python -W ignore ref8.py scenes/slot-3.json scenes/slot-4.json scenes/slot-5.json scenes/slot-6.json scenes/slot-7.json && FORM=form1b python -W ignore sc_lab.py slot-3,slot-4,slot-5,slot-6,slot-7 cell=1/.5 out=out.jsonl && FORM=form python -W ignore sc_lab.py slot-3,slot-4,slot-5,slot-6,slot-7 cell=1/.5 out=out.jsonl
p1	python -W ignore gen8.py law 3 law 4 law 5 law 6 law 7 law 8 && python -W ignore ref8.py scenes/law-3.json scenes/law-4.json scenes/law-5.json scenes/law-6.json scenes/law-7.json scenes/law-8.json && FORM=form1b python -W ignore warn.py law-3,law-4,law-5,law-6,law-7,law-8 cell=1/.5 fresh=1 out=out.jsonl && FORM=form_lab python -W ignore sc_lab.py law-1,law-3,law-4,law-5,law-6,law-7,law-8 cell=1/.5 lean=1 out=out.jsonl
