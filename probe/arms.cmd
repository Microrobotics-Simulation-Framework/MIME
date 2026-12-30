d1	python -W ignore run.py out.jsonl discs:0.1 discs:0.1:gs=3:mult=2 discs:0.1:h=.5 discs:0.1:gs=3:mult=2:h=.5 discs:0.1discs:0.1:mode=medial discs:0.1discs:0.1:mode=medial:h=.5
d2	python -W ignore run.py out.jsonl discs:0.01 discs:0.01:gs=3:mult=2 discs:0.01:h=.5 discs:0.01:gs=3:mult=2:h=.5 discs:0.01discs:0.01:mode=medial discs:0.01discs:0.01:mode=medial:h=.5
d3	python -W ignore run.py out.jsonl discs:0.003 discs:0.003:gs=3:mult=2 discs:0.003:h=.5 discs:0.003:gs=3:mult=2:h=.5 discs:0.003discs:0.003:mode=medial discs:0.003discs:0.003:mode=medial:h=.5
dl	python -W ignore run.py out.jsonl discs:1e-2:tru=0 discs:1e-2:h=.5:tru=0 discs:1e-2:reg=1e-12:tru=0 discs:1e-2:reg=1e-14:tru=0 discs:1e-2:nf=4:tru=0 discs:1e-3:tru=0 discs:1e-3:h=.5:tru=0 discs:1e-3:reg=1e-12:tru=0 discs:1e-3:reg=1e-14:tru=0 discs:1e-3:nf=4:tru=0 discs:1e-4:tru=0 discs:1e-4:h=.5:tru=0 discs:1e-4:reg=1e-12:tru=0 discs:1e-4:reg=1e-14:tru=0 discs:1e-4:nf=4:tru=0 discs:1e-5:tru=0 discs:1e-5:h=.5:tru=0 discs:1e-5:reg=1e-12:tru=0 discs:1e-5:reg=1e-14:tru=0 discs:1e-5:nf=4:tru=0
t1	python -W ignore run.py out.jsonl three:0.03 three:0.03:gs=3:mult=2 three:0.03:h=.5 three:0.03:gs=3:mult=2:h=.5
t2	python -W ignore run.py out.jsonl three:0.003 three:0.003:gs=3:mult=2 three:0.003:h=.5 three:0.003:gs=3:mult=2:h=.5
f1	python -W ignore run.py out.jsonl flat:0.03 flat:0.03:gs=3:mult=2 flat:0.03:h=.5 flat:0.03:gs=3:mult=2:h=.5 flat:0.03flat:0.03:m=0:gs=3:mult=2 flat:0.03flat:0.03:gs=3:mult=2:h=.25
b1	python -W ignore run.py out.jsonl lbox:0 lbox:0:gs=3:mult=2 lbox:0:h=.5 lbox:0:gs=3:mult=2:h=.5 lbox:0lbox:0:m=0:gs=3:mult=2 lbox:0lbox:0:gs=3 lbox:0lbox:0:gs=3:mult=2:h=.25 lbox:0lbox:0:gs=5:m=5:mult=2
r0	python -W ignore run.py out.jsonl round:0 round:0:gs=3:mult=2 round:0:h=.5 round:0:gs=3:mult=2:h=.5
v0	python -W ignore run.py out.jsonl vee:0 vee:0:gs=3:mult=2 vee:0:h=.5 vee:0:gs=3:mult=2:h=.5
r1	python -W ignore run.py out.jsonl roundd:0 roundd:0:gs=3:mult=2 roundd:0:h=.5 roundd:0:gs=3:mult=2:h=.5 roundd:0roundd:0:m=0:gs=3:mult=2 roundd:0roundd:0:gs=3:mult=2:h=.25
r2	python -W ignore run.py out.jsonl roundd:0.1 roundd:0.1:gs=3:mult=2 roundd:0.1:h=.5 roundd:0.1:gs=3:mult=2:h=.5 roundd:0.1roundd:0.1:gs=3:mult=2:h=.25
v1	python -W ignore run.py out.jsonl veed:-0.1 veed:-0.1:gs=3:mult=2 veed:-0.1:h=.5 veed:-0.1:gs=3:mult=2:h=.5 veed:-0.1veed:-0.1:m=0:gs=3:mult=2 veed:-0.1veed:-0.1:gs=3:mult=2:h=.25
v2	python -W ignore run.py out.jsonl veed:-0.15 veed:-0.15:gs=3:mult=2 veed:-0.15:h=.5 veed:-0.15:gs=3:mult=2:h=.5
