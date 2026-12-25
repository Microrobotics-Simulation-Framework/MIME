R2_0p1	mkdir -p out && python pw.py out/R2_0p1.jsonl mot=sq,sl g=0.1 R=2 h=1 arm=P,P:2:1,LS,B,B2,XB,XB2,LA shift=3,4,5 eig=1 && python pw.py out/R2_0p1.jsonl mot=sq,sl g=0.1 R=2 h=8,16 arm=B,B2
R2_0p01	mkdir -p out && python pw.py out/R2_0p01.jsonl mot=sq,sl g=0.01 R=2 h=1 arm=P,P:2:1,LS,B,B2,XB,XB2,LA shift=3,4,5 eig=1 && python pw.py out/R2_0p01.jsonl mot=sq,sl g=0.01 R=2 h=8,16 arm=B,B2
R20_0p1	mkdir -p out && python pw.py out/R20_0p1.jsonl mot=sq,sl g=0.1 R=20 h=1 arm=P,P:2:1,LS,B,B2,XB,XB2,LA shift=3,4,5 eig=1 && python pw.py out/R20_0p1.jsonl mot=sq,sl g=0.1 R=20 h=8,16 arm=B,B2
R20_0p01	mkdir -p out && python pw.py out/R20_0p01.jsonl mot=sq,sl g=0.01 R=20 h=1 arm=P,P:2:1,LS,B,B2,XB,XB2,LA shift=3,4,5 eig=1 && python pw.py out/R20_0p01.jsonl mot=sq,sl g=0.01 R=20 h=8,16 arm=B,B2
