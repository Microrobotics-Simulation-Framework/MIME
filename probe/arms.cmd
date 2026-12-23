n1	python sd_run.py n1.jsonl --case S6d.soft0.4999 --pose 1 --steps 50 --set threads=4,K_max=0
n2	python sd_run.py n2.jsonl --case S6d.soft0.4999 --pose 2 --steps 50 --set threads=4,K_max=0
n3	python sd_run.py n3.jsonl --case S6d.soft0.4999 --pose 3 --steps 50 --set threads=4,K_max=0
n4	python sd_run.py n4.jsonl --case S6d.soft0.4999 --pose 4 --steps 50 --set threads=4,K_max=0
n5	python sd_run.py n5.jsonl --case S6d.soft0.4999 --pose 5 --steps 50 --set threads=4,K_max=0
f1	python sd_run.py f1.jsonl --case S6d.soft0.4999 --pose 1 --steps 50 --budget 1500 --set threads=4
f2	python sd_run.py f2.jsonl --case S6d.soft0.4999 --pose 2 --steps 50 --budget 1500 --set threads=4
f3	python sd_run.py f3.jsonl --case S6d.soft0.4999 --pose 3 --steps 50 --budget 1500 --set threads=4
f4	python sd_run.py f4.jsonl --case S6d.soft0.4999 --pose 4 --steps 50 --budget 1500 --set threads=4
f5	python sd_run.py f5.jsonl --case S6d.soft0.4999 --pose 5 --steps 50 --budget 1500 --set threads=4
