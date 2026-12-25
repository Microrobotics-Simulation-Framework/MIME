d-1-0	mkdir -p out && python run.py win side 0 1 1 Q,QT 4,7,10,13 1
d-1-1	mkdir -p out && python run.py win side 1 1 1 Q,QT 4,7,10,13 1
d-1-2	mkdir -p out && python run.py win side 2 1 1 Q,QT 4,7,10,13 1
d-1-3	mkdir -p out && python run.py win side 3 1 1 Q,QT 4,7,10,13 1
f-1	mkdir -p out && BIRTH=1 python run.py win side 31 2 1 QT 4,7,10,13 1
d-10-0	mkdir -p out && python run.py win side 0 1 10 Q,QT 4,7,10,13 1
d-10-1	mkdir -p out && python run.py win side 1 1 10 Q,QT 4,7,10,13 1
d-10-2	mkdir -p out && python run.py win side 2 1 10 Q,QT 4,7,10,13 1
d-10-3	mkdir -p out && python run.py win side 3 1 10 Q,QT 4,7,10,13 1
f-10	mkdir -p out && BIRTH=1 python run.py win side 31 2 10 QT 4,7,10,13 1
d-100-0	mkdir -p out && python run.py win side 0 1 100 Q,QT 4,7,10,13 1
d-100-1	mkdir -p out && python run.py win side 1 1 100 Q,QT 4,7,10,13 1
d-100-2	mkdir -p out && python run.py win side 2 1 100 Q,QT 4,7,10,13 1
d-100-3	mkdir -p out && python run.py win side 3 1 100 Q,QT 4,7,10,13 1
f-100	mkdir -p out && BIRTH=1 python run.py win side 31 2 100 QT 4,7,10,13 1
d-1000-0	mkdir -p out && python run.py win side 0 1 1000 Q,QT 4,7,10,13 1
d-1000-1	mkdir -p out && python run.py win side 1 1 1000 Q,QT 4,7,10,13 1
d-1000-2	mkdir -p out && python run.py win side 2 1 1000 Q,QT 4,7,10,13 1
d-1000-3	mkdir -p out && python run.py win side 3 1 1000 Q,QT 4,7,10,13 1
f-1000	mkdir -p out && BIRTH=1 python run.py win side 31 2 1000 QT 4,7,10,13 1
c-10-0	mkdir -p out && python run.py win comb 0 1 10 QT 5,9,13 1
c-10-1	mkdir -p out && python run.py win comb 1 1 10 QT 5,9,13 1
c-1000-0	mkdir -p out && python run.py win comb 0 1 1000 QT 5,9,13 1
c-1000-1	mkdir -p out && python run.py win comb 1 1 1000 QT 5,9,13 1
h2-0	mkdir -p out && python run.py win side 40 2 100 QT 4,7,10,13 2
h2-1	mkdir -p out && python run.py win side 41 2 100 QT 4,7,10,13 2
h4-0	mkdir -p out && python run.py win side 40 2 100 QT 4,7,10,13 4
h4-1	mkdir -p out && python run.py win side 41 2 100 QT 4,7,10,13 4
p1-10-0	mkdir -p out && python run.py path 0 10 QT 5 1
p2-10-0	mkdir -p out && python run.py path 0 10 QT 5 2
p1-10-1	mkdir -p out && python run.py path 1 10 QT 5 1
p2-10-1	mkdir -p out && python run.py path 1 10 QT 5 2
p1-100-0	mkdir -p out && python run.py path 0 100 QT 5 1
p2-100-0	mkdir -p out && python run.py path 0 100 QT 5 2
p1-100-1	mkdir -p out && python run.py path 1 100 QT 5 1
p2-100-1	mkdir -p out && python run.py path 1 100 QT 5 2
film	mkdir -p out && python run.py film P,T,Q,QT,Po,Qo
n	mkdir -p out && NGP=11 python run.py win side 0 1 1000 Q,QT 10,13 1
