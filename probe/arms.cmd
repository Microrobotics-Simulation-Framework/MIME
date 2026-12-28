m3r	python run.py m2h3r.json scene=m fields=chi+lay0+lay1c+film1c h=.5 al=0 n=4 direct=cg
t3r	python run.py t2h3r.json scene=t fields=chi+lay0+lay1c+film1c h=.5 al=0 n=4 direct=cg
q2d	python run.py q2h2d.json scene=q fields=chi+lay0+lay1c+film1c h=.66666666667 al=4e4 n=4 direct=cg
q3r	python run.py q2h3r.json scene=q fields=chi+lay0+lay1c+film1c h=.5 al=0 n=4 direct=cg
t4r	python run.py t2h4r.json scene=t fields=chi+lay0+lay1c+film1c h=.33333333333 al=0 n=3 direct=cg
t3d	python run.py t2h3d.json scene=t fields=chi+lay0+lay1c+film1c h=.5 al=4e4 n=3 direct=cg
reach	python run.py m2R3.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=6 reach=3 loads=0,3 ; python run.py m2R4.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=6 reach=4 loads=0,3
room	python run.py m3h1r.json scene=m fields=chi+lay0c+lay1c+film1c h=1 al=0 n=5 loads=0,3
S1	python run.py S1h1r.json scene=S fields=chi+lay0+lay1c h=1 al=0 n=5 direct=cg
P2	python run.py P2h1r.json scene=P fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 direct=cg
refqa	python refrest.py ref-q1.json q 10 10 1 rest+mid+dense
refqb	python refrest.py ref-q2.json q 14 13 1 rest+mid+dense
