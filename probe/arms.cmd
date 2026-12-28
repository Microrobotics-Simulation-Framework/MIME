f3g	MID=3 SG=10000 MHB=.125 python -W ignore mfoot.py out.jsonl 10:.02:1:6:4 -v
f8g	MID=8 SG=10000 MHB=.125 python -W ignore mfoot.py out.jsonl 10:.02:1:6:4 -v
f8	MID=8 MHB=.125 python -W ignore mfoot.py out.jsonl 15:.02:1:6:4 -v
t3g	MID=3 SG=10000 python -W ignore march.py out.jsonl tri:10:.02:.6:6
t8g	MID=8 SG=10000 python -W ignore march.py out.jsonl tri:10:.02:.6:6
t8	MID=8 python -W ignore march.py out.jsonl tri:30:.02:.6:6
