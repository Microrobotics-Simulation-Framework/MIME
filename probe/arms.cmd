CF	python -W ignore slow.py out.jsonl case=corner who=form G=100/1000 N=3 N2=.5 T=100/200/300/310
CS	python -W ignore slow.py out.jsonl case=corner who=form G=100/1000 N=3 N2=.5 T=100/200/300/310 hot=7 hb=0
CR	python -W ignore slow.py out.jsonl case=corner who=ref G=100/1000 N=3 N2=.5 T=100/200/300/310
CQ	python -W ignore slow.py out.jsonl case=corner who=ref G=100/1000 N=3 N2=.5 T=100/200/300/310 q=.7
