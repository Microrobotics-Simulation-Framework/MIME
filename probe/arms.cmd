v1	for s in 1 100 10000; do python -W ignore soft3.py block-$s-0.35-10000; done
v2	for s in 1 100 10000; do python -W ignore soft3.py block-$s-0.35-1000; done
v3	for s in 1 100 10000; do python -W ignore soft3.py cant-$s-10000; done
v4	for s in 1 100 10000; do python -W ignore soft3.py sheet-$s-0.1-3.0-0.1-10000; done
