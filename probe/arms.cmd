b1	for s in 1 100 10000; do python -W ignore soft3.py block-$s-0.35-0; done
b2	for s in 1 100 10000; do python -W ignore soft3.py cant-$s-0; done
b3	for s in 1 100 10000; do python -W ignore soft3.py block-$s-0.35-1000 "near=(.05,.15)" "lay=(1,)"; done
b4	for s in 1 100 10000; do python -W ignore soft3.py cant-$s-10000 "near=(.05,.15)" "lay=(1,)"; done
s1	for s in sheet-100-0.1-0-None-0 sheet-100-0.05-0-None-0 sheet-10000-0.05-0-None-0; do python -W ignore soft3.py $s; done
s2	for s in sheet-1-0.1-3.0-None-0 sheet-100-0.1-3.0-None-0 sheet-10000-0.1-3.0-None-0; do python -W ignore soft3.py $s; done
s3	for s in sheet-1-0.1-0-0.1-0 sheet-100-0.1-0-0.1-0 sheet-10000-0.1-0-0.1-0; do python -W ignore soft3.py $s; done
s4	for s in sheet-1-0.1-3.0-0.1-0 sheet-100-0.1-3.0-0.1-0 sheet-10000-0.1-3.0-0.1-0; do python -W ignore soft3.py $s; done
s5	for s in sheet-1-0.05-3.0-0.1-0 sheet-100-0.05-3.0-0.1-0 sheet-10000-0.05-3.0-0.1-0; do python -W ignore soft3.py $s; done
