t4	MID=3 python -W ignore march.py out.jsonl tri:30:.02:.4:6 tri:30:.02:.4:3
t6	MID=3 python -W ignore march.py out.jsonl tri:30:.02:.6:6
m6	MID=3 MHB=.125 python -W ignore mfoot.py out.jsonl 30:.02:1:6:4 -v
m3	MID=3 MHB=.125 python -W ignore mfoot.py out.jsonl 30:.02:1:3:4 -v
h6	MID=3 MHB=.125 python -W ignore mfoot.py out.jsonl 30:.02:.5:6:4 -v
