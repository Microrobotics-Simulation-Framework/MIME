Z0	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=form dm=600/1/1/2
Z1	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=form dm=600/1/1/.25
Z2	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=form dm=600/1/1/2 q=.5
Z3	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=form dm=600/1/1/.25 q=.5
Z4	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=form dm=600/1/1/.25 q=.5 hot=7
Z5	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=form dm=600/1/1/.25 q=.5 f=.5
Z6	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=ref dm=600/1/1/.25 q=.5
Z7	python -W ignore slow.py out.jsonl case=floor s=.001 T=3000/3000/3000/3030 who=ref dm=600/1/1/2
