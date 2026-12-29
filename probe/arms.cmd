B1	python -W ignore slow.py out.jsonl who=form case=corner G=100/1000 N=3 N2=.5 T=100/200/300/310 d0=.2/.2/.2/.05 dm=60/60/60/.5 nb=6
B2	python -W ignore slow.py out.jsonl who=ref case=corner G=100/1000 N=3 N2=.5 T=100/200/300/310 d0=.2/.2/.2/.05 dm=60/60/60/.5 nb=6
B3	python -W ignore slow.py out.jsonl who=form case=floor s=.001 T=3000/6000/9000/9030 dm=600/600/600/1 nb=6
B4	python -W ignore slow.py out.jsonl who=ref case=floor s=.001 T=3000/6000/9000/9030 dm=600/600/600/1 nb=6
