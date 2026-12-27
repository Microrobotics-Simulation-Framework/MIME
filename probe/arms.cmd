s1	python -W ignore two.py a.json scene=free steps=4 s=100 vars=u:1e-2:0 ; python -W ignore toy3.py b.json steps=2 s=1e4 load=nearwall vars=u:1e-2:0,u:1e-2:1,c:1e-1:0,c:1e-2:0,c:1e-2:1
s2	python -W ignore plate3.py a.json h=1 most=90
