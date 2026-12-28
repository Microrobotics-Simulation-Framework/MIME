o1	for s in "tfloor-100-0-0.35-0.1-0 n=7" "tfloor-100-0-0.35-0.5-0 n=6" "floor-100-0.1-0 n=7" "fresh-block-553872 n=6"; do python -W ignore run.py $s old=1 top=5; done
o2	python -W ignore run.py ghost-100-0-0.1 old=1 n=6
o4	python -W ignore run.py two-100-10-0.01-0 old=1 n=7
o5	python -W ignore run.py two-100-10-0.03-0 old=1 n=7
o6	for s in "tfloor-100-0.1-0.1-0.1-0 n=6" "sheet-100-0.1-3.0-0.01-0 n=6" "fresh-sheet-553872 n=5"; do python -W ignore run.py $s old=1 top=5; done
