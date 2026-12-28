d100	python -W ignore dense.py out.jsonl disc:1e6:100:o disc:10:100:o box:1e6:100:o
d1000	python -W ignore dense.py out.jsonl disc:1e6:1000:o disc:10:1000:o box:1e6:1000:o
d10000	python -W ignore dense.py out.jsonl disc:1e6:10000:o box:1e6:10000:o
l100	python -W ignore dense.py out.jsonl L:1e6:100:dn L:1e6:100:d
l1000	python -W ignore dense.py out.jsonl L:1e6:1000:dn L:10:1000:dn
