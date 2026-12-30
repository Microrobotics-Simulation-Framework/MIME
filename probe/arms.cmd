f4	FORM=form1c python -W ignore sc.py flats-1e-3,three cell=1/.5 out=out.jsonl
f5	FORM=form1c python -W ignore sc.py post,flats-1e-4 cell=1/.5 out=out.jsonl
f6	FORM=form1c python -W ignore sc.py joined,joined-dense,block-soft,pair,corners cell=1/.5 out=out.jsonl
f7	FORM=form1c python -W ignore sc.py ell,ell-stiff,ell-skin,ell-squeeze,tee,plus,plus-soft,stair,ell-dense cell=1/.5 out=out.jsonl
f8	FORM=form1c python -W ignore sc.py floor-level,floor-tilt,floor-ball,floor-soft,law-fibre,law-pores,law-skin,law-1,law-2,slot-1,squeeze-soft,squeeze-mid,squeeze-halves cell=1/.5 out=out.jsonl
