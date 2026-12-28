m3	python -W ignore mfoot.py out.jsonl 30:.02:1:3:4 -v
m6	python -W ignore mfoot.py out.jsonl 30:.02:1:6:4 -v
h6	python -W ignore mfoot.py out.jsonl 30:.02:.5:6:4 -v
c3	CUTS="(0.,)" python -W ignore mfoot.py out.jsonl 30:.02:1:3:4 -v
c6	CUTS="(0.,)" python -W ignore mfoot.py out.jsonl 30:.02:1:6:4 -v
m3d	python -W ignore mfoot.py out.jsonl 60:.01:1:3:4 -v
o6	OFF="(.62,.46)" python -W ignore mfoot.py out.jsonl 30:.02:1:6:4 -v
