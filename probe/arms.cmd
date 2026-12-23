s0	python sd_run.py s0.jsonl --steps 25 --dump 5 --start 2:1:0.3:0 --set threads=4,K_max=0
z0	python sd_run.py z0.jsonl --steps 25 --dump 5 --start 0:0:0.3:0.4 --set threads=4,K_max=0
v2	python sd_run.py v2.jsonl --steps 25 --dump 5 --start 4:2:0.3:0.4 --set threads=4,K_max=0
e8	python sd_run.py e8.jsonl --steps 25 --dump 5 --start 2:1:0.3:0.8 --set threads=4,K_max=0
kb	python sd_run.py kb.jsonl --steps 50 --dump 5 --set threads=4,K_max=0
m12	python sd_run.py m12.jsonl --steps 50 --dump 5 --set threads=4,K_max=0,mp=12
m3	python sd_run.py m3.jsonl --steps 50 --dump 5 --set threads=4,K_max=0,mp=3
kd	python sd_run.py kd.jsonl --dt .02 --steps 100 --dump 10 --set threads=4,K_max=0
kh	python sd_run.py kh.jsonl --steps 50 --dump 5 --budget 3000 --set threads=4,K_max=0,h=.5
kr	python sd_run.py kr.jsonl --steps 50 --dump 5 --set threads=4,K_max=0,ridge=0,kinks=0
n0	python sd_run.py n0.jsonl --case S6d.soft0.4999 --steps 50 --dump 5 --set threads=4,K_max=0
nd	python sd_run.py nd.jsonl --case S6d.soft0.4999 --dt .02 --steps 100 --dump 10 --set threads=4,K_max=0
nm	python sd_run.py nm.jsonl --case S6d.soft0.4999 --steps 50 --dump 5 --set threads=4,K_max=0,mp=12
