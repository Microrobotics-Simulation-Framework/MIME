f0	FORM=form1c python -W ignore sc.py ball,ball-soft,ball-100,ball-1000,box,box-tilt,box-100,turn-100,box-1000,turn-1000 cell=1/.5 out=out.jsonl
f1	FORM=form1c python -W ignore sc.py rounds-1e-2,rounds-1e-4 cell=1/.5 out=out.jsonl
f2	FORM=form1c python -W ignore sc.py rounds-1e-5,rounds-rigid-1e-5 cell=1/.5 out=out.jsonl
f3	FORM=form1c python -W ignore sc.py rounds3,end cell=1/.5 out=out.jsonl
