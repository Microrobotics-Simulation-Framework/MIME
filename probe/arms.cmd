r1_0p01_h2	mkdir -p out && python pw2.py out/r1_0p01_h2.jsonl mot=sq,sl g=0.01 t=0.05,0.2,0.5 h=2 arm=P,P:2:1,LS,B,B2 shift=0,1 rest=1
r0_0p1	mkdir -p out && python pw2.py out/r0_0p1.jsonl mot=sq,sl g=0.1 t=0.05,0.2,0.5 h=1 arm=P,P:2:1,L:3,LS,B,B2 shift=0,1,2 rest=0
r0_0p1_h2	mkdir -p out && python pw2.py out/r0_0p1_h2.jsonl mot=sq,sl g=0.1 t=0.05,0.2,0.5 h=2 arm=P,P:2:1,LS,B,B2 shift=0,1 rest=0
r0_0p01	mkdir -p out && python pw2.py out/r0_0p01.jsonl mot=sq,sl g=0.01 t=0.05,0.2,0.5 h=1 arm=P,P:2:1,L:3,LS,B,B2 shift=0,1,2 rest=0
r0_0p01_h2	mkdir -p out && python pw2.py out/r0_0p01_h2.jsonl mot=sq,sl g=0.01 t=0.05,0.2,0.5 h=2 arm=P,P:2:1,LS,B,B2 shift=0,1 rest=0
x1	mkdir -p out && python pw.py out/x1.jsonl mot=sq,sl g=0.5,0.2,0.1,0.05,0.02,0.01 eps=0.3 lam=1 h=1 arm=P:2:1,XB2,L:2,L:3 shift=0,1,2 eig=1 && python pw.py out/x1.jsonl mot=sq,sl g=0.5,0.2,0.1,0.05,0.02,0.01 eps=0.3 lam=1 h=32 arm=B
x0p5	mkdir -p out && python pw.py out/x0p5.jsonl mot=sq,sl g=0.5,0.2,0.1,0.05,0.02,0.01 eps=0.3 lam=0.5 h=1 arm=P:2:1,XB2,L:2,L:3 shift=0,1,2 eig=1 && python pw.py out/x0p5.jsonl mot=sq,sl g=0.5,0.2,0.1,0.05,0.02,0.01 eps=0.3 lam=0.5 h=32 arm=B
