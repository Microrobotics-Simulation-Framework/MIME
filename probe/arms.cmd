m1r	python run.py m0h1r.json scene=m fields=chi+lay h=1 al=0 n=5 ; python run.py m1h1r.json scene=m fields=chi+lay0+lay1c h=1 al=0 n=5 ; python run.py m2h1r.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5
m1m	python run.py m0h1m.json scene=m fields=chi+lay h=1 al=200 n=5 ; python run.py m1h1m.json scene=m fields=chi+lay0+lay1c h=1 al=200 n=5 ; python run.py m2h1m.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=200 n=5
m1d	python run.py m0h1d.json scene=m fields=chi+lay h=1 al=4e4 n=5 ; python run.py m1h1d.json scene=m fields=chi+lay0+lay1c h=1 al=4e4 n=5 ; python run.py m2h1d.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=5
m2r	python run.py m0h2r.json scene=m fields=chi+lay h=.66666666667 al=0 n=4 direct=cg ; python run.py m2h2r.json scene=m fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=4 direct=cg
m2m	python run.py m2h2m.json scene=m fields=chi+lay0+lay1c+film1c h=.66666666667 al=200 n=4 direct=cg
p1r	python run.py p0h1r.json scene=p fields=chi+lay h=1 al=0 n=5 ; python run.py p1h1r.json scene=p fields=chi+lay0+lay1c h=1 al=0 n=5 ; python run.py p2h1r.json scene=p fields=chi+lay0+lay1c+film1c h=1 al=0 n=5
p1m	python run.py p0h1m.json scene=p fields=chi+lay h=1 al=200 n=5 ; python run.py p1h1m.json scene=p fields=chi+lay0+lay1c h=1 al=200 n=5 ; python run.py p2h1m.json scene=p fields=chi+lay0+lay1c+film1c h=1 al=200 n=5
p1d	python run.py p0h1d.json scene=p fields=chi+lay h=1 al=4e4 n=5 ; python run.py p1h1d.json scene=p fields=chi+lay0+lay1c h=1 al=4e4 n=5 ; python run.py p2h1d.json scene=p fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=5
p2r	python run.py p0h2r.json scene=p fields=chi+lay h=.66666666667 al=0 n=4 direct=cg ; python run.py p2h2r.json scene=p fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=4 direct=cg
p2m	python run.py p2h2m.json scene=p fields=chi+lay0+lay1c+film1c h=.66666666667 al=200 n=4 direct=cg
t1	python run.py t2h1r.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 ; python run.py t2h1m.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=200 n=5 ; python run.py t2h1d.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=5
t2r	python run.py t2h2r.json scene=t fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=4
t2d	python run.py t2h2d.json scene=t fields=chi+lay0+lay1c+film1c h=.66666666667 al=4e4 n=4 direct=cg
q1	python run.py q2h1r.json scene=q fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 ; python run.py q2h1m.json scene=q fields=chi+lay0+lay1c+film1c h=1 al=200 n=5 ; python run.py q2h1d.json scene=q fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=5
q2r	python run.py q2h2r.json scene=q fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=4
U	python run.py mU2h1r.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=4 tie=0 loads=0,3 ; python run.py mU2h2r.json scene=m fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=4 tie=0 loads=0,3 direct=cg most=150
Fld	python run.py mBfh1r.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 by=field loads=0,3 ; python run.py mBfh1d.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 by=field loads=0,3
pts	python run.py m2n7.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=7 steps=0 ; python run.py m2s4.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=4 sub=.5 steps=0
eps	python run.py m2e1e-4.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=1e-4 loads=0,3 ; python run.py m2e1e-8.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=1e-8 loads=0,3 ; python run.py m2e1e-10.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=1e-10 loads=0,3 ; python run.py m2e0.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=0 loads=0,3
epsd	python run.py m2de1e-4.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=1e-4 loads=0,3 ; python run.py m2de1e-8.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=1e-8 loads=0,3
eigr	python eig.py eig-m0r1e-6.json scene=m fields=chi+lay h=1 al=0 n=5 eps=1e-6 ; python eig.py eig-m2r1e-6.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=1e-6 ; python eig.py eig-m2r0.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 eps=0
eigd	python eig.py eig-t2d1e-6.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=1e-6 ; python eig.py eig-t2d0.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 eps=0
eigp	python eig.py eig-q2r.json scene=q fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 ; python eig.py eig-t2h2r.json scene=t fields=chi+lay0+lay1c+film1c h=.66666666667 al=0 n=4
S0	python run.py S0h1r.json scene=S fields=chi+lay h=1 al=0 n=5
S2	python run.py S2h1r.json scene=S fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 direct=cg
S2m	python run.py S2h1m.json scene=S fields=chi+lay0+lay1c+film1c h=1 al=200 n=5 direct=cg
S2d	python run.py S2h1d.json scene=S fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 direct=cg Ls=.005/.04/.32
refma	python refrest.py ref-m1.json m 10 10 1 rest+mid+dense
refmb	python refrest.py ref-m2.json m 14 13 1 rest+mid+dense
refpa	python refrest.py ref-p1.json p 10 10 1 rest+mid+dense
refpb	python refrest.py ref-p2.json p 14 13 1 rest+mid+dense
refta	python refrest.py ref-t1.json t 10 10 1 rest+mid+dense
reftb	python refrest.py ref-t2.json t 14 13 1 rest+mid+dense
