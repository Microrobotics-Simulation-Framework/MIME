lp	python -W ignore run.py out.jsonl plain:L:.01:1 plain:L:.01:.5 plain:L:1:1 plain:L:1:.5 plain:L:100:1 plain:L:100:.5 plain:L:10000:1 plain:L:10000:.5 plain:L:100:1:turned plain:L:100:.5:turned plain:L:.01:1:nostill
lf	python -W ignore run.py out.jsonl flow:L:100:0:.5 flow:L:100:1:.5 flow:L:100:100:.5 flow:L:100:10000:.5 sponge:L:1:1:10:10 sponge:L:1:1000:10:10
lg	python -W ignore run.py out.jsonl sponge:L:1:10000000:10:10 sponge:L:.5:1000:10:10 flow:L:100:0:1 flow:L:100:1:1 flow:L:100:100:1 flow:L:100:10000:1 flow:L:100:100000000:1
f1	python -W ignore run.py out.jsonl fresh:2463393254:1:1 fresh:2463393254:9:1 fresh:2463393254:1:.5 fresh:2463393254:9:.5
f3	python -W ignore run.py out.jsonl fresh:2463393254:3:1 fresh:2463393254:11:1 fresh:2463393254:3:.5 fresh:2463393254:11:.5
f5	python -W ignore run.py out.jsonl fresh:2463393254:5:1 fresh:2463393254:13:1 fresh:2463393254:5:.5 fresh:2463393254:13:.5
f7	python -W ignore run.py out.jsonl fresh:2463393254:7:1 fresh:2463393254:15:1 fresh:2463393254:7:.5 fresh:2463393254:15:.5
