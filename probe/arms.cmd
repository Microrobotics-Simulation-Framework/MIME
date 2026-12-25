cj0	python ex.py joint con=0 forms=C,C2,E n=4,6,8,12,20 cfl=.15
cj1e2	python ex.py joint con=1e2 forms=C,C2,E n=4,6,8,12,20 cfl=.15
cj1e4	python ex.py joint con=1e4 forms=C,C2,E n=4,6,8,12,20 cfl=.15
cj1e6	python ex.py joint con=1e6 forms=C,C2,E n=4,6,8,12,20 cfl=.15
cg	python ex.py grade con=1e4 forms=C,C2,E n=4,6,8,12,20
cr0.5	python ex.py rod rat=0.5 ref=0 forms=C,C2,T nt=6,12,20,30 turns=5
cr1.2	python ex.py rod rat=1.2 ref=0 forms=C,C2,T nt=6,12,20,30 turns=5
cr3	python ex.py rod rat=3 ref=0 forms=C,C2,T nt=6,12,20,30 turns=5
cr40	python ex.py rod rat=1.2 asp=40 nx=8 ref=0 forms=C,C2,T nt=12,30,60,240 turns=2
cb	python ex.py conv s=10 ref=0 K=1 t=20 n=20,50,100,400 amp=.3 forms=C,C2,T
cbI	python ex.py conv s=10 ref=0 K=inf t=20 n=20,50,100,400 amp=.3 forms=C,C2,T
cs	python ex.py conv s=1 ref=0 K=1 t=20 n=20,50,100,400 amp=1.5 forms=C,C2,T
fold	python ex.py joint con=0 amp=1.2 t=4 n=20,40,80,160,320 forms=C,C2,T
foldI	python ex.py joint con=0 K=inf amp=1.2 t=4 n=20,40,80,160,320 forms=C,C2
f0	python ex.py joint con=0 ref=0 f32=1 forms=C,C2 n=60,240
f1e2	python ex.py joint con=1e2 ref=0 f32=1 forms=C,C2 n=60,240
f1e4	python ex.py joint con=1e4 ref=0 f32=1 forms=C,C2 n=60,240
f1e6	python ex.py joint con=1e6 ref=0 f32=1 forms=C,C2 n=60,240
f1e8	python ex.py joint con=1e8 ref=0 f32=1 forms=C,C2 n=60,240
fg	python ex.py grade con=1e6 ref=0 f32=1 forms=C,C2 n=60,240
mx1e4p	python ex.py soft f32=1 plate=1 mixed=1 K=1e4 forms=C,C2 ss=1,1e-2,1e-6,1e-12
mx1e4	python ex.py soft f32=1 mixed=1 K=1e4 forms=C,C2 ss=1,1e-2,1e-6,1e-12
mx1e6p	python ex.py soft f32=1 plate=1 mixed=1 K=1e6 forms=C,C2 ss=1,1e-2,1e-6,1e-12
mx1e6	python ex.py soft f32=1 mixed=1 K=1e6 forms=C,C2 ss=1,1e-2,1e-6,1e-12
p1	python ex.py joint con=1e4 forms=C,C2 maxit=1 n=30,60,120,240
p2	python ex.py joint con=1e4 forms=C,C2 maxit=2 n=30,60,120,240
p3	python ex.py joint con=1e4 forms=C,C2 maxit=3 n=30,60,120,240
p4	python ex.py joint con=1e4 forms=C,C2 maxit=4 n=30,60,120,240
pr1	python ex.py rod rat=1.2 ref=0 forms=C,C2 maxit=1 nt=60,240 turns=3
pr2	python ex.py rod rat=1.2 ref=0 forms=C,C2 maxit=2 nt=60,240 turns=3
pr3	python ex.py rod rat=1.2 ref=0 forms=C,C2 maxit=3 nt=60,240 turns=3
long0	python ex.py rod rat=0 forms=C2 ref=1 nt=60,240 turns=20
long1	python ex.py rod rat=1.2 forms=C2 ref=1 nt=60,240 turns=20
long3	python ex.py rod rat=3 forms=C2 ref=1 nt=60,240 turns=12
t0I	python ex.py joint con=0 K=inf forms=C2
t0	python ex.py joint con=0 forms=C2
r40a	python ex.py rod rat=1.2 asp=40 nx=8 forms=T,C ref=0 fp=1 nt=60,120,240 turns=2
r40b	python ex.py rod rat=1.2 asp=40 nx=8 forms=T,C ref=0 nt=60,120,240 turns=2
