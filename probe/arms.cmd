s1000	python arm.py s1000.jsonl sweep 1000
s100	python arm.py s100.jsonl sweep 100
s10	python arm.py s10.jsonl sweep 10
s1	python arm.py s1.jsonl sweep 1
s01	python arm.py s01.jsonl sweep 0.1
n1000	python arm.py n1000.jsonl sweep 1000 tr=0
n100	python arm.py n100.jsonl sweep 100 tr=0
w05h	python arm.py w05h.jsonl sweep 1000 W=0.5 forms=snap,klin,kflat
w2h	python arm.py w2h.jsonl sweep 1000 W=2 Nc=14 forms=snap,klin,kflat
w05l	python arm.py w05l.jsonl sweep 10 W=0.5 forms=snap,klin,kflat
w2l	python arm.py w2l.jsonl sweep 10 W=2 Nc=14 forms=snap,klin,kflat
r36h	python arm.py r36h.jsonl sweep 1000 Rp=3.6 Nc=14 forms=snap,klin,kflat,still
r36l	python arm.py r36l.jsonl sweep 10 Rp=3.6 Nc=14 forms=snap,klin,kflat,still
f1000	python arm.py f1000.jsonl fast 1000 n=5,20,80,320 forms=snap,kflat
f10	python arm.py f10.jsonl fast 10 n=5,20,80,320 forms=snap,kflat
f01	python arm.py f01.jsonl fast 0.1 n=5,20,80,320 forms=snap,kflat
x1000	python arm.py x1000.jsonl sweep 1000 n=5120 forms=snap,klin,kflat
x10	python arm.py x10.jsonl sweep 10 n=5120 forms=snap,klin,kflat
e1e5	python arm.py e1e5.jsonl energy 100000 n=5,20,80,320 forms=snap,klin,kflat,fade,coef,nodal
e1000	python arm.py e1000.jsonl energy 1000 n=5,20,80,320 forms=snap,klin,kflat,fade,coef,nodal
e10	python arm.py e10.jsonl energy 10 n=5,20,80 forms=snap,klin,kflat,fade,coef,nodal
e01	python arm.py e01.jsonl energy 0.1 n=5,20,80 forms=snap,klin,kflat,fade,coef,nodal
b1000	python birth.py b1000.jsonl 1000 5,20,80,320
b100	python birth.py b100.jsonl 100 5,20,80,320
b1	python birth.py b1.jsonl 1 5,20,80,320
b1000x	python birth.py b1000x.jsonl 1000 1280
r2	for N in 1 2 4 8 12 16; do python eig.py 2 $N 2; done
r3	for a in "1 1" "1 2" "2 1" "3 1" "4 1"; do python eig.py 3 $a; done
