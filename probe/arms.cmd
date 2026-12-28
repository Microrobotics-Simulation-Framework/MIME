i1	python -W ignore lay3.py two-100-10-0.01-0
i2	python -W ignore lay3.py two-100-10-0.03-0
t1	python -W ignore tpair.py .05 0 0
t2	python -W ignore tpair.py .05 0 .3
t3	python -W ignore tpair.py .05 1000 0 top=6
p1	for k in 1e6 1e8; do python -W ignore run.py rplate-0.1-0.03-0 stiff=$k tag=rplate-0.1-0.03-0-$k; done
h1	python -W ignore run.py tfloor-100-0-0.35-0.1-0 h=.5
