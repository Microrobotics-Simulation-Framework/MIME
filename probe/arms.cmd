t01	mkdir -p out && python fa.py out/t01.jsonl mot=sl g=0.01 h=1 arm=LS,LN,L shift=0,1,2 eig=1 && python fa.py out/t01.jsonl mot=sl g=0.01 h=2,4,8,16,32 arm=LS,LN
t001	mkdir -p out && python fa.py out/t001.jsonl mot=sl g=0.001 h=1 arm=LS,LN,L shift=0,1,2 eig=1 && python fa.py out/t001.jsonl mot=sl g=0.001 h=2,4,8,16,32 arm=LS,LN
t1e4	mkdir -p out && python fa.py out/t1e4.jsonl mot=sl g=1e-4 h=1 arm=LS,LN,L shift=0,1,2 eig=1 && python fa.py out/t1e4.jsonl mot=sl g=1e-4 h=2,4,8,16,32 arm=LS,LN
t1e5	mkdir -p out && python fa.py out/t1e5.jsonl mot=sl,sq g=1e-5,1e-6 h=1,2 arm=LS,LN,L,B shift=0,1,2 eig=1 && python fa.py out/t1e5.jsonl mot=sl g=1e-5 h=4,8,16,32 arm=LS,LN
wb	mkdir -p out && python fa.py out/wb.jsonl mot=sq,sl g=0.001 eps=0.3 lam=0.125 h=1,2 arm=LA,P,L,LS,B,XS,XB shift=0,1 eig=1 && python fa.py out/wb.jsonl mot=sq,sl g=0.001 eps=0.3 lam=0.5 h=1,2 arm=LA,P,L,LS,B,XS,XB shift=0,1 eig=1
wc1	mkdir -p out && for f in 1.05 1.2; do python fa.py out/wc.jsonl mot=sq,sl g=0.001,1e-4 h=1 arm=LS rowgapf=$f shift=0,1 eig=1 || exit 1; done
wc2	mkdir -p out && for s in 0.01 0.05; do python fa.py out/wc.jsonl mot=sq,sl g=0.001,1e-4 h=1 arm=LS rowshift=$s shift=0,1 eig=1 || exit 1; done && python fa.py out/wc.jsonl mot=sq,sl g=0.001,1e-4 h=1 arm=L,LS,LA shift=0,1 eig=1
