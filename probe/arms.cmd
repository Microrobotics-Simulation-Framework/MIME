g10	FORM=form1c python -W ignore sc.py hairpin-2,slot-2 cell=1/.5 out=out.jsonl
g12	FORM=form1c python -W ignore sc.py notch-1,notch-2 cell=1/.5 out=out.jsonl
g16	FORM=form1c python -W ignore sc.py ell-stiff,box,ball,joined cell=1/.5 lift=.1 out=out.jsonl && FORM=form1c python -W ignore sc.py ell-stiff,box,ball,joined cell=1/.5 lift=10 out=out2.jsonl
g17	FORM=form1c python -W ignore sc.py box,slot-1,post cell=.5 ng=12 out=out.jsonl
