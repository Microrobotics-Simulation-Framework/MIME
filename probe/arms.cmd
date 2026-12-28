b3	python -W ignore scal.py B .5 .01,1 1000 > out.jsonl
c1	python -W ignore scal.py C .5 > out.jsonl
f1	UNI_FAC=.5 python -W ignore scal.py B .5 1 0 > out.jsonl
f2	UNI_FAC=.5 python -W ignore scal.py B 1 1,1e4 0 > out.jsonl
