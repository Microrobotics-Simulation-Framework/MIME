w1	for s in 1 100 10000; do python -W ignore soft3.py block-$s-0.35-0; done
w2	for s in 1 100 10000; do python -W ignore soft3.py block-$s-0.35-1000; done
w3	for s in 1 100 10000; do python -W ignore soft3.py block-$s-0.35-10000; done
w4	for s in 1 100 10000; do python -W ignore soft3.py cant-$s-10000; done
w5	for s in 1 10000; do python -W ignore soft3.py press-$s-0.3-0 pl=.75; done
w6	for s in 1 100; do python -W ignore soft3.py press-$s-0.1-0 pl=.75; done
w7	for s in 100 10000; do python -W ignore soft3.py press-$s-0.03-0 pl=.75; done
w8	for s in 1 100; do python -W ignore soft3.py press-$s-0.1-1000 pl=.75; done
w9	for s in 100 10000; do python -W ignore soft3.py press-$s-0.1-10000 pl=.75; done
u1	for s in 1 100; do python -W ignore soft3.py sheet-$s-0.1-3.0-0.1-10000; done
h1	for s in 100 1 10000; do python -W ignore soft3.py block-$s-0.35-0 h=.5; done
h2	python -W ignore soft3.py press-100-0.1-0 h=.5 pl=.5
h3	for s in 100 10000; do python -W ignore soft3.py sheet-$s-0.1-0-0.1-0 h=.5; done
h4	for s in 10000 100; do python -W ignore soft3.py sheet-$s-0.05-3.0-0.1-0 h=.5; done
