r4propx-a	python t2.py disc - 1 && python t2.py dd 0.1 100
r4propx-b	python t2.py dd 0.1 1 && python t2.py dd 1e-3 1
r4propx-c	python t2.py dd 1e-5 1 && python t2.py dd 1e-6 1
r4propx-d	python run.py dd 0.1 1 1 A:disc,A:disc:flat,A:gen,A:gen:flat 8,16,32
