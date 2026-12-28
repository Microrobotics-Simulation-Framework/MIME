t1	for s in 500034 553872 971161; do python truth.py fresh-press-$s; done
t2	for s in 553872 971161 500034; do python truth.py fresh-block-$s; done
t3	for s in 553872 971161 500034; do python truth.py fresh-sheet-$s; done
t4	for s in 553872 971161 500034; do python truth.py fresh-bent-$s; done
t5	for s in 553872 971161 500034; do python truth.py fresh-slanted-$s - shell; done
t6	for s in two-100-10-0.1-0 two-100-10-0.01-0 two-100-10-0.1-10000; do python truth.py $s; done
t7	for s in press-100-0.01-0 sheet-100-0.1-0-0.01-0 sheet-100-0.1-3.0-0.01-0; do python truth.py $s; done
t8	for s in tfloor-100-0-0.35-0.1-0 tfloor-100-0.1-0.1-0.1-0 tfloor-100-0-0.35-0.5-0; do python truth.py $s y low; done
t9	for s in floor-100-0.1-0 side-100-0.1-0 side-100-0.5-0; do python truth.py $s; done
t10	for s in curl-100-0.1-0.9-0 curl-100-0.1-0.6-0; do python truth.py $s; done
t11	for s in rplate-0.1-0.03-0 rplate-0.1-0.3-0; do python truth.py $s; done; for s in carried-0 carried-10000; do python truth.py $s -; done
t12	python truth.py cant-1-10000 - shell; python truth.py rtilt-10000 - shell
c1	for s in fresh-slanted-553872 fresh-block-553872 fresh-block-971161 fresh-block-500034; do python -W ignore soft3.py $s; done
c1d	for s in fresh-slanted-971161 fresh-slanted-500034; do python -W ignore soft3m.py $s; done
c2	python -W ignore soft3.py fresh-press-553872 pl=.75
c3	python -W ignore soft3.py fresh-press-971161 pl=.75
c4	for s in 553872 971161 500034; do python -W ignore soft3.py fresh-sheet-$s; done
c5	for s in 553872 971161 500034; do python -W ignore soft3.py fresh-bent-$s; done
