a2	python -W ignore scal.py A 1 1e4 > out.jsonl
a3	python -W ignore scal.py A .5 .01 > out.jsonl
a4	python -W ignore scal.py A .5 1e4 > out.jsonl
b1	python -W ignore scal.py B .5 .01,1 0 > out.jsonl
b2	python -W ignore scal.py B .5 100,1e4 0 > out.jsonl
b3	python -W ignore scal.py B .5 .01,1 1000 > out.jsonl
b4	python -W ignore scal.py B .5 100,1e4 1000 > out.jsonl
c1	python -W ignore scal.py C .5 > out.jsonl
