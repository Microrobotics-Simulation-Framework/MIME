t1	python -W ignore run.py o.json lv=1:far1.25:59/1:box1.25:110 "ar=59,50;59,59;59,110;50,50" n=6
t2	python -W ignore run.py o5.json lv=1:all:59 n=5; python -W ignore run.py o8.json lv=1:all:59 n=8 beta=2.5
t3	python -W ignore bi3.py o.json 4 4 1.5 f1; python -W ignore bi3.py o2.json 4 3 1 f1
t4	python -W ignore run.py o4.json pose=t02 lv=1:all:59 n=4 cap=.7; python -W ignore run.py o5.json pose=t02 lv=1:all:59 n=5 cap=.6
