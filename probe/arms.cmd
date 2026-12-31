a	python det.py Q1 .25 .05 weak=1e-5 stop=1e5
b	python det.py Q1 .25 .025 weak=1e-5 stop=1e5
c	python det.py Q1 .5 .05 weak=4e-5 stop=1e5; python det.py Q1 .5 .025 weak=4e-5 stop=1e5
h	python det.py vtbH .25 .05 T=.6 weak=1e-5 stop=1e5; python det.py ntbH .25 .05 T=.6 weak=1e-5 stop=1e5
