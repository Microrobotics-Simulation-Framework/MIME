tc0	python -W ignore tune.py l1c box-100,rounds3,joined-dense res.jsonl
tc1	python -W ignore tune.py l1c hairpin,notch res.jsonl
tb0	python -W ignore tune.py l1b box-100,rounds3,joined-dense res.jsonl
tb1	python -W ignore tune.py l1b hairpin,notch res.jsonl
tj0	python -W ignore tune.py joi box-100,rounds3,joined-dense res.jsonl 0/2
tj1	python -W ignore tune.py joi box-100,rounds3,joined-dense res.jsonl 1/2
