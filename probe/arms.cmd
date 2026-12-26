a	python -W ignore ke.py a.json scene=plate gap=0.1 L=3 top=1 j=0
b	python -W ignore ke.py b.json scene=cube gap=0.1 L=3 top=1 j=0 && python -W ignore ke.py b2.json scene=cube gap=0.5 L=1 top=1 j=0,10 path=0,34
c	python -W ignore ke.py c.json scene=ball gap=0.1 L=3 beta=1.5 j=0 && python -W ignore ke.py c2.json scene=ball gap=0.5 L=1 beta=1.5 j=0,1
