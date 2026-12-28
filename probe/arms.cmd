c6	for s in two-100-10-0.1-0 two-100-10-0.01-0; do python -W ignore soft3.py $s; done
c6d	python -W ignore soft3m.py two-100-10-0.1-10000
c7	for s in sheet-100-0.1-0-0.01-0 sheet-100-0.1-3.0-0.01-0; do python -W ignore soft3.py $s; done
c7p	python -W ignore soft3.py press-100-0.01-0 pl=.75
c8	for s in tfloor-100-0.1-0.1-0.1-0 tfloor-100-0-0.35-0.5-0 floor-100-0.1-0 ceil-100-0.1-0 side-100-0.1-0 side-100-0.5-0; do python -W ignore soft3.py $s; done
c9	for s in curl-100-0.1-0.9-0 curl-100-0.1-0.6-0; do python -W ignore soft3.py $s; done
c10	for k in 1e6 1e8; do for s in carried-0 rtilt-0; do python -W ignore soft3.py $s stiff=$k tag=$s-$k; done; done
c11	for k in 1e6 1e8; do for s in carried-10000 rtilt-10000; do python -W ignore soft3m.py $s stiff=$k tag=$s-$k; done; done
c12	for k in 1e6 1e8; do for s in rplate-0.1-0.03-0 rplate-0.1-0.3-0; do python -W ignore soft3.py $s stiff=$k tag=$s-$k; done; done
c13	for s in ghost-100-0-0.4 ghostsheet-100-0-0.1 ghost-100-1000-0.1; do python -W ignore soft3.py $s; done
c14	for a in 0 1000; do for g in 0.88 0.895 0.905 0.92; do python -W ignore soft3.py floor-100-$g-$a; done; done
c15	python -W ignore soft3.py block-100-0.35-1000 wit=1e-9 top=8; python -W ignore soft3.py sheet-100-0.1-0-0.1-0 fine=False tag=nofine
h1	for s in fresh-block-553872 fresh-slanted-553872; do python -W ignore soft3.py $s h=.5; done
h2	python -W ignore soft3.py fresh-bent-553872 h=.5
h3	python -W ignore soft3.py fresh-sheet-500034 h=.5
