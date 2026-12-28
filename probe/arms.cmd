s2	for s in sheet-1-0.1-3.0-None-0 sheet-100-0.1-3.0-None-0 sheet-10000-0.1-3.0-None-0; do python -W ignore soft3.py $s; done
s4	for s in sheet-1-0.1-3.0-0.1-0 sheet-100-0.1-3.0-0.1-0 sheet-10000-0.1-3.0-0.1-0; do python -W ignore soft3.py $s; done
s5	for s in sheet-1-0.05-3.0-0.1-0 sheet-100-0.05-3.0-0.1-0 sheet-10000-0.05-3.0-0.1-0; do python -W ignore soft3.py $s; done
nr	python -W ignore soft3.py sheet-100-0.1-0-0.1-0 nr=9 tag=ctl_nr9_sheet-100-0.1-0-0.1-0
d1	for s in 100 10000; do python -W ignore soft3.py sheet-$s-0.1-3.0-0.1-10000 "near=(.05,.15)" "lay=(1,)"; done
d2	python -W ignore soft3.py sheet-100-0.1-3.0-0.1-10000 "near=(.05,.15)" "lay=(1,)" wall=False wit=30 tag=ctl_nofloorlayer
