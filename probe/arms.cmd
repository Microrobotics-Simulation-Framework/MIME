e0	FORM=form python -W ignore warn_la2.py speck,speck-box,speck-soft,sq-sheet,big-small-box,L-weld,T-weld,L-arm,chain3 cell=1/.5 fresh=1 out=out.jsonl
e1	FORM=form python -W ignore warn_la2.py L-corner,tee-1e3,unlike,stiff-skin,stiff-bar,sq-near,wall-block,grow-soft,heavy,span cell=1/.5 fresh=1 out=out.jsonl
e2	FORM=form python -W ignore warn_la2.py plug,big-small,crowd,L-foot,tip-1e-4,dense-1e4,cross cell=1/.5 fresh=1 out=out.jsonl
e3	FORM=form python -W ignore warn_la2.py slant-block,sq-slot,L-tuck cell=1/.5 fresh=1 out=out.jsonl
