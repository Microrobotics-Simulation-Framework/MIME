d0	FORM=form1c python -W ignore sc.py ball,box,ball-soft,block-soft,box-tilt,ball-100,ball-1000,floor-level,floor-tilt,floor-ball,corners cell=1/.5 out=out.jsonl
d1	FORM=form1c python -W ignore sc.py end,rounds3,three cell=1/.5 out=out.jsonl
d2	FORM=form1c python -W ignore sc.py box-100,turn-100,box-1000,turn-1000,floor-soft,pair cell=1/.5 out=out.jsonl
d3	FORM=form1c python -W ignore sc.py rounds-1e-2,rounds-1e-4,rounds-1e-5,rounds-rigid-1e-5,flats-1e-3 cell=1/.5 out=out.jsonl
d4	FORM=form1c python -W ignore sc.py post cell=1/.5 out=out.jsonl
d5	FORM=form1c python -W ignore sc.py flats-1e-4 cell=1/.5 out=out.jsonl
d6	FORM=form1c python -W ignore sc.py joined,joined-dense cell=1/.5 out=out.jsonl
d7	FORM=form1c python -W ignore sc.py ell,ell-stiff,ell-skin,ell-squeeze,tee,plus,plus-soft,stair,ell-dense cell=1/.5 out=out.jsonl
