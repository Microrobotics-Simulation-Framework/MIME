q1	python prec.py 1. | tee q1.txt
q2	python prec.py .5 | tee q2.txt
q4	python prec.py .25 | tee q4.txt
t	python touch.py | tee t.txt
n	python null.py | tee n.txt
c3	python runs.py closing "h=1.0,drop=1e-12,fine=1" | tee c3.txt
d1	python runs.py film "form='W',h=1.0,delta=1.0" | tee d1.txt
d2	python runs.py film "form='W',h=1.0,delta=2.5" | tee d2.txt
