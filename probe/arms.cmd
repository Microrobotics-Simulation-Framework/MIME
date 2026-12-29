A1	python -W ignore slow.py out.jsonl case=pair who=form G=100/1000 nb=6
A2	python -W ignore slow.py out.jsonl case=pair who=ref G=100/1000 nb=6
A3	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=form dm=600/1/1/.25 nb=6
A4	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=form dm=600/1/1/.25 nb=6 q=.5
