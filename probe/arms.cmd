turn	python ex.py turn
conv0	python ex.py conv s=1 K=1 n=40,80,160,320,640 t=4
conv1	python ex.py conv s=1 K=100 n=40,80,160,320,640 t=4
conv2	python ex.py conv s=0.1 K=1 n=40,80,160,320,640 t=4
conv3	python ex.py conv s=0.01 K=1 n=40,80,160,320,640 t=4
vol1	python ex.py conv ref=0 s=1 K=1 t=20 amp=.6 n=100,200,400,800 forms=H,Hm,T,Tm,F,C
vol1e2	python ex.py conv ref=0 s=1 K=1e2 t=20 amp=.6 n=100,200,400,800 forms=H,Hm,T,Tm,F,C
vol1e4	python ex.py conv ref=0 s=1 K=1e4 t=20 amp=.6 n=100,200,400,800 forms=H,Hm,T,Tm,F,C
volinf	python ex.py conv ref=0 s=1 K=inf t=20 amp=.6 n=100,200,400,800 forms=H,Hm,T,Tm,F,C
rod0-0	python ex.py rod rat=0 forms=H ref=1 nt=60,240,960 turns=5
rod0-1	python ex.py rod rat=0 forms=F,T ref=0 nt=60,240,960 turns=3
rod0-2	python ex.py rod rat=0 forms=E ref=0 nt=60,240,960 turns=5
rod0-3	python ex.py rod rat=0 forms=C ref=0 nt=60,240,960 turns=5
rod0-4	python ex.py rod rat=0 forms=C2 ref=0 nt=60,240,960 turns=5
rod0.5-0	python ex.py rod rat=0.5 forms=H ref=1 nt=60,240,960 turns=5
rod0.5-1	python ex.py rod rat=0.5 forms=F,T ref=0 nt=60,240,960 turns=3
rod0.5-2	python ex.py rod rat=0.5 forms=E ref=0 nt=60,240,960 turns=5
rod0.5-3	python ex.py rod rat=0.5 forms=C ref=0 nt=60,240,960 turns=5
rod0.5-4	python ex.py rod rat=0.5 forms=C2 ref=0 nt=60,240,960 turns=5
rod1.2-0	python ex.py rod rat=1.2 forms=H ref=1 nt=60,240,960 turns=5
rod1.2-1	python ex.py rod rat=1.2 forms=F,T ref=0 nt=60,240,960 turns=3
rod1.2-2	python ex.py rod rat=1.2 forms=E ref=0 nt=60,240,960 turns=5
rod1.2-3	python ex.py rod rat=1.2 forms=C ref=0 nt=60,240,960 turns=5
rod1.2-4	python ex.py rod rat=1.2 forms=C2 ref=0 nt=60,240,960 turns=5
rod2-0	python ex.py rod rat=2 forms=H ref=1 nt=60,240,960 turns=5
rod2-1	python ex.py rod rat=2 forms=F,T ref=0 nt=60,240,960 turns=3
rod2-2	python ex.py rod rat=2 forms=E ref=0 nt=60,240,960 turns=5
rod2-3	python ex.py rod rat=2 forms=C ref=0 nt=60,240,960 turns=5
rod2-4	python ex.py rod rat=2 forms=C2 ref=0 nt=60,240,960 turns=5
rod3-0	python ex.py rod rat=3 forms=H ref=1 nt=60,240,960 turns=5
rod3-1	python ex.py rod rat=3 forms=F,T ref=0 nt=60,240,960 turns=3
rod3-2	python ex.py rod rat=3 forms=E ref=0 nt=60,240,960 turns=5
rod3-3	python ex.py rod rat=3 forms=C ref=0 nt=60,240,960 turns=5
rod3-4	python ex.py rod rat=3 forms=C2 ref=0 nt=60,240,960 turns=5
rodK-0	python ex.py rod rat=1.2 K=1e4 forms=H,Hm,T,Tm ref=1 nt=60,240,960 turns=1
rodK-1	python ex.py rod rat=1.2 K=1e4 forms=C,C2,E ref=0 nt=60,240,960 turns=1
rodI	python ex.py rod rat=1.2 K=inf forms=H,T,C,C2 ref=0 nt=60,240,960 turns=1
rod40-0	python ex.py rod rat=1.2 asp=40 nx=8 forms=H,T ref=1 nt=60,240,960 turns=2
rod40-1	python ex.py rod rat=1.2 asp=40 nx=8 forms=C ref=0 nt=60,240,960 turns=2
rod40-2	python ex.py rod rat=1.2 asp=40 nx=8 forms=C2 ref=0 nt=60,240,960 turns=2
soft1	python ex.py soft K=1 forms=H,T,F,C,C2
soft1f	python ex.py soft f32=1 K=1 forms=H,T,C,C2 ss=1,1e-2,1e-6,1e-12
soft1p	python ex.py soft plate=1 K=1 forms=H,T,F,C,C2
soft1pf	python ex.py soft f32=1 plate=1 K=1 forms=H,T,C,C2 ss=1,1e-2,1e-6,1e-12
soft1e4	python ex.py soft K=1e4 forms=H,T,F,C,C2
soft1e4f	python ex.py soft f32=1 K=1e4 forms=H,T,C,C2 ss=1,1e-2,1e-6,1e-12
soft1e4p	python ex.py soft plate=1 K=1e4 forms=H,T,F,C,C2
soft1e4pf	python ex.py soft f32=1 plate=1 K=1e4 forms=H,T,C,C2 ss=1,1e-2,1e-6,1e-12
soft1e6	python ex.py soft K=1e6 forms=H,T,F,C,C2
soft1e6f	python ex.py soft f32=1 K=1e6 forms=H,T,C,C2 ss=1,1e-2,1e-6,1e-12
soft1e6p	python ex.py soft plate=1 K=1e6 forms=H,T,F,C,C2
soft1e6pf	python ex.py soft f32=1 plate=1 K=1e6 forms=H,T,C,C2 ss=1,1e-2,1e-6,1e-12
softinf	python ex.py soft K=inf forms=H,T,F,C,C2
softinff	python ex.py soft f32=1 K=inf forms=H,T,C,C2 ss=1,1e-2,1e-6,1e-12
softinfp	python ex.py soft plate=1 K=inf forms=H,T,F,C,C2
softinfpf	python ex.py soft f32=1 plate=1 K=inf forms=H,T,C,C2 ss=1,1e-2,1e-6,1e-12
joint0	python ex.py joint con=0 forms=H,T,C
joint1e2	python ex.py joint con=1e2 forms=H,T,C,C2
joint1e3	python ex.py joint con=1e3 forms=H,T,C,C2
joint1e4	python ex.py joint con=1e4 forms=H,T,C,C2
joint1e6	python ex.py joint con=1e6 forms=H,T,C,C2
joint0I	python ex.py joint con=0 K=inf forms=H,T,C
grade1e2	python ex.py grade con=1e2 forms=H,T,C,C2,E
grade1e4	python ex.py grade con=1e4 forms=H,T,C,C2,E
grade1e6	python ex.py grade con=1e6 forms=H,T,C,C2,E
