one	mkdir -p out && python -W ignore sep.py out/a.jsonl small:0 && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 small:0 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 small:0
