et1	python run.py e-t2h1r.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=1e-8 sub=.5 ; python run.py e-t2h1m.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=200 n=5 eps=1e-8 sub=.5 ; python run.py e-t2h1d.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=1e-8 sub=.5
et2	python run.py e-t2h2r.json scene=t fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=5 eps=1e-8 sub=.5 direct=cg ; python run.py e-t2h2m.json scene=t fields=chi+lay0+lay1c+film1c h=.66666666667 al=200 n=4 eps=1e-8 sub=.5 direct=cg
et2d	python run.py e-t2h2d.json scene=t fields=chi+lay0+lay1c+film1c h=.66666666667 al=4e4 n=3 eps=1e-8 sub=.5 direct=cg
et3	python run.py e-t2h3r.json scene=t fields=chi+lay0+lay1c+film1c h=.5 al=0 n=4 eps=1e-8 sub=.5 direct=cg
et3d	python run.py e-t2h3d.json scene=t fields=chi+lay0+lay1c+film1c h=.5 al=4e4 n=3 eps=1e-8 sub=.5 direct=cg
et4	python run.py e-t2h4r.json scene=t fields=chi+lay0+lay1c+film1c h=.33333333333 al=0 n=3 eps=1e-8 sub=.5 direct=cg
eq1	python run.py e-q2h1r.json scene=q fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=1e-8 sub=.5 ; python run.py e-q2h1m.json scene=q fields=chi+lay0+lay1c+film1c h=1 al=200 n=5 eps=1e-8 sub=.5 ; python run.py e-q2h1d.json scene=q fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=1e-8 sub=.5
eq2	python run.py e-q2h2r.json scene=q fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=5 eps=1e-8 sub=.5 direct=cg ; python run.py e-q2h2m.json scene=q fields=chi+lay0+lay1c+film1c h=.66666666667 al=200 n=4 eps=1e-8 sub=.5 direct=cg
eq2d	python run.py e-q2h2d.json scene=q fields=chi+lay0+lay1c+film1c h=.66666666667 al=4e4 n=3 eps=1e-8 sub=.5 direct=cg
eq3	python run.py e-q2h3r.json scene=q fields=chi+lay0+lay1c+film1c h=.5 al=0 n=4 eps=1e-8 sub=.5 direct=cg
eq3d	python run.py e-q2h3d.json scene=q fields=chi+lay0+lay1c+film1c h=.5 al=4e4 n=3 eps=1e-8 sub=.5 direct=cg
eq4	python run.py e-q2h4r.json scene=q fields=chi+lay0+lay1c+film1c h=.33333333333 al=0 n=3 eps=1e-8 sub=.5 direct=cg
em2	python run.py e-m2h2r.json scene=m fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=4 eps=1e-8 sub=.5 direct=cg
em3	python run.py e-m2h3r.json scene=m fields=chi+lay0+lay1c+film1c h=.5 al=0 n=3 eps=1e-8 sub=.5 direct=cg
eR	python run.py e-m2dR3.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=1e-8 sub=.5 reach=3 loads=0,3 steps=0 big=16000
eR4	python run.py e-m2dR4.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=1e-8 sub=.5 reach=4 loads=0,3 steps=0 big=16000
e3	python run.py e-m3dt.json scene=t fields=chi+lay0c+lay1c+film1c h=1 al=4e4 n=4 eps=1e-8 sub=.5 loads=0,3 big=16000
eU	python run.py e-mU2r.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=1e-8 sub=.5 tie=0 loads=0,3 ; python run.py e-mU2d.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=1e-8 sub=.5 tie=0 steps=0 big=16000
eU0	python run.py e-mU0r.json scene=m fields=chi+lay h=1 al=0 n=5 eps=1e-8 sub=.5 tie=0 loads=0,3 ; python run.py e-mU0d.json scene=m fields=chi+lay h=1 al=4e4 n=4 eps=1e-8 sub=.5 tie=0 loads=0,3 big=16000 ; python run.py e-mU2h2r.json scene=m fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=4 eps=1e-8 sub=.5 tie=0 loads=0,3 direct=cg
eS	python run.py e-S2r.json scene=S fields=chi+lay0+lay1c+film1c h=1 al=0 n=4 eps=1e-8 sub=.5 direct=cg
eP	python run.py e-P2r.json scene=P fields=chi+lay0+lay1c+film1c h=1 al=0 n=4 eps=1e-8 sub=.5 direct=cg
eSm	python run.py e-S2m.json scene=S fields=chi+lay0+lay1c+film1c h=1 al=200 n=4 eps=1e-8 sub=.5 direct=cg
eSd	python run.py e-S2d.json scene=S fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=3 eps=1e-8 sub=.5 direct=cg loads=0,1,2,3
