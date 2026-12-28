m6	MID=3 MHB=.125 python -W ignore mfoot.py out.jsonl 30:.02:1:6:4 -v
h6	MID=3 MHB=.125 python -W ignore mfoot.py out.jsonl 30:.02:.5:6:4 -v
m3	MID=3 MHB=.125 python -W ignore mfoot.py out.jsonl 30:.02:1:3:4 -v
f8	MID=8 MHB=.125 python -W ignore mfoot.py out.jsonl 15:.02:1:6:4 -v
f3g	MID=3 SG=10000 MHB=.125 python -W ignore mfoot.py out.jsonl 10:.02:1:6:4 -v
f8g	MID=8 SG=10000 MHB=.125 python -W ignore mfoot.py out.jsonl 10:.02:1:6:4 -v
t2	MID=3 python -W ignore march.py out.jsonl tri:30:.02:.2:6
s	python -W ignore fresh.py out.jsonl 1701468918 10 11; python -W ignore fresh.py out.jsonl 1701468918 38 39
