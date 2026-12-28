o0	python -W ignore run.py tfloor-100-0-0.35-0.1-0 old=1 top=5
o1	python -W ignore run.py tfloor-100-0-0.35-0.5-0 old=1 top=5; python -W ignore run.py floor-100-0.1-0 old=1 top=5; python -W ignore run.py fresh-block-553872 old=1 top=5
o2	python -W ignore run.py ghost-100-0-0.1 old=1 top=5
o3	python -W ignore run.py ghost-100-1000-0.1 old=1 top=5
o4	python -W ignore run.py two-100-10-0.01-0 old=1 top=5
o5	python -W ignore run.py two-100-10-0.03-0 old=1 top=5
o6	python -W ignore run.py floor-100-0.905-1000 old=1 top=5; python -W ignore run.py ceil-100-0.1-0 old=1 top=5; python -W ignore run.py side-100-0.5-0 old=1 top=5
