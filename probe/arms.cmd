r6atd_w1	DD=leandd python -W ignore jump.py o.jsonl box .00390625 zoom
r6atd_w2	KW='{"ridge":1e-11}' python -W ignore jump.py o.jsonl box .00390625 zoom
r6atd_w3	KW='{"ridge":1e-9}' python -W ignore jump.py o.jsonl box .00390625 zoom
r6atd_w4	KW='{"nq":20}' python -W ignore jump.py o.jsonl box .00390625 zoom
r6atd_g1d	python -W ignore d.py brk.py o.jsonl rest gon_.0003_96
r6atd_g2d	python -W ignore d.py brk.py o.jsonl rest gon_.0001_96
r6atd_g3d	python -W ignore d.py brk.py o.jsonl rest gon_.0001_300
r6atd_g1b	python -W ignore brk.py o.jsonl rest gon_.0003_96
r6atd_g2b	python -W ignore brk.py o.jsonl rest gon_.0001_96
r6atd_g3b	python -W ignore brk.py o.jsonl rest gon_.0001_300
r6atd_g4d	python -W ignore d.py brk.py o.jsonl step gon_.001_96,gon_.0003_96 1e4
r6atd_g4b	python -W ignore brk.py o.jsonl step gon_.001_96,gon_.0003_96 1e4
r6atd_i0	python -W ignore free.py o.jsonl T disclow 1
r6atd_i1	python -W ignore free.py o.jsonl T disclow 1.6
r6atd_i2	python -W ignore free.py o.jsonl B disclow 1
r6atd_i3	python -W ignore free.py o.jsonl D disclow 1
