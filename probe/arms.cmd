w1	python -W ignore steps.py o.json h=1 gap=0.1 plan=glued:32:2,glued:64:2,glued:32:3 keep=10
w2	python -W ignore steps.py o.json h=1 gap=0.1 plan=glued:32:2 reach=99 keep=10; python -W ignore steps.py p.json h=1 gap=0.1 plan=glued:32:2 rich=0 keep=10; python -W ignore steps.py q.json h=1 gap=0.1 plan=glued:32:2 rich=3 keep=10
w3	python -W ignore steps.py o.json h=0.5 gap=0.1 plan=glued:64:2 keep=15
w4	python -W ignore steps.py o.json h=0.5 gap=0.1 plan=glued:32:2 rich=0 keep=15
w5	python -W ignore steps.py o.json h=0.5 gap=0.1 plan=glued:32:2 rich=1 keep=15
