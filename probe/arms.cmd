r1_0p1_h2	mkdir -p out && python pw2.py out/r1_0p1_h2.jsonl mot=sq,sl g=0.1 t=0.05,0.2,0.5 h=2 arm=P,P:2:1,LS,B,B2 shift=0,1 rest=1
r1_0p01	mkdir -p out && python pw2.py out/r1_0p01.jsonl mot=sq,sl g=0.01 t=0.05,0.2,0.5 h=1 arm=P,P:2:1,L:3,LS,B,B2 shift=0,1,2 rest=1
r1_0p1_p21	mkdir -p out && python pw2.py out/r1_0p1_p21.jsonl mot=sq,sl g=0.1 t=0.05,0.2,0.5 h=1 arm=P:2:1 shift=0,1,2 rest=1
e3	mkdir -p out && python pw.py out/e3.jsonl mot=sq,sl g=0.1 h=1 arm=P:2:1,XB2,L:2 shift=-1,1 ox=0.137 doy=1e-3 eig=1 && python pw.py out/e3.jsonl mot=sq,sl g=0.1 h=1 arm=P:2:1,XB2,L:2 shift=-1,1 ox=0.137 doy=1e-5 eig=1 && python pw.py out/e3.jsonl mot=sq,sl g=0.1 h=1 arm=P:2:1,XB2,L:2 shift=-1,1 ox=0.137 doy=1e-7 eig=1
