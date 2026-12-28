v1a	for s in tfloor-100-0-0.35-0.1-0 tfloor-100-0.1-0.1-0.1-0 floor-100-0.1-0; do python -W ignore run.py $s rich='(0,1.5)'; done
v1b	for s in ghost-100-0-0.1 fresh-block-553872; do python -W ignore run.py $s rich='(0,1.5)'; done
v1c	python -W ignore run.py two-100-10-0.01-0 rich='(0,1.5)'
v2a	for s in tfloor-100-0-0.35-0.1-0 tfloor-100-0.1-0.1-0.1-0 floor-100-0.1-0; do python -W ignore run.py $s rich='(2.,0)'; done
v2b	for s in ghost-100-0-0.1 fresh-block-553872; do python -W ignore run.py $s rich='(2.,0)'; done
v2c	python -W ignore run.py two-100-10-0.01-0 rich='(2.,0)'
v3a	for s in tfloor-100-0-0.35-0.1-0 tfloor-100-0.1-0.1-0.1-0 floor-100-0.1-0; do python -W ignore run.py $s rich='(0,1.5)' way='dict(dl=.45)'; done
v3b	for s in ghost-100-0-0.1 fresh-block-553872; do python -W ignore run.py $s rich='(0,1.5)' way='dict(dl=.45)'; done
v3c	python -W ignore run.py two-100-10-0.01-0 rich='(0,1.5)' way='dict(dl=.45)'
