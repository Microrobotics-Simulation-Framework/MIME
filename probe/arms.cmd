q0	python -W ignore twotri.py ours psq@0.7853981634+psq@0.7853981634 .1,.01,.001 0
q1	BOTH=0 python -W ignore twotri.py ours psq@0.7853981634+psq@0.7853981634 .1,.01,.001 1
n0	python -W ignore twotri.py ours pfin+pfin .1,.01,.001 0
n1	BOTH=0 python -W ignore twotri.py ours pfin+pfin .1,.01,.001 1
f0	python -W ignore twotri.py ours psq+psq@0.7853981634 .1,.01,.001 0
f1	python -W ignore twotri.py ours psq+psq@0.7853981634 .01,.001 1
b0	python -W ignore twotri.py ours psq+psq .1,.01,.001 0
o0	DX=.6 python -W ignore twotri.py ours psq@0.7853981634+psq@0.7853981634 .01 0; DX=.05 python -W ignore twotri.py ours pfin+pfin .01,.001 0
ja	CORN=.0002 python -W ignore twotri.py judge psq@0.7853981634+psq@0.7853981634 .1,.01 1,.7; CORN=.00005 python -W ignore twotri.py judge psq@0.7853981634+psq@0.7853981634 .001 1,.7
jb	CORN=.0002 python -W ignore twotri.py judge pfin+pfin .1,.01 1,.7; CORN=.00005 python -W ignore twotri.py judge pfin+pfin .001 1,.7
jc	CORN=.0002 python -W ignore twotri.py judge psq+psq@0.7853981634 .1,.01 1,.7; CORN=.00005 python -W ignore twotri.py judge psq+psq@0.7853981634 .001 1,.7
jd	CORN=.0002 python -W ignore twotri.py judge psq+psq .1,.01,.001 1; DX=.6 CORN=.0002 python -W ignore twotri.py judge psq@0.7853981634+psq@0.7853981634 .01 1; DX=.05 CORN=.0002 python -W ignore twotri.py judge pfin+pfin .01,.001 1
