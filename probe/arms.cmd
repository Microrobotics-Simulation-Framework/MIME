cm	python -W ignore run.py out.jsonl discs:0.1:mode=medial discs:0.1:mode=medial:h=.5 discs:0.01:mode=medial discs:0.01:mode=medial:h=.5 discs:0.003:mode=medial discs:0.003:mode=medial:h=.5
cf	python -W ignore run.py out.jsonl flat:0.03:m=0:gs=3:mult=2 flat:0.03:gs=3:mult=2:h=.25 flat:0.03:h=.25 flat:0.03:gs=3:h=.5
cb	python -W ignore run.py out.jsonl lbox:0:m=0:gs=3:mult=2 lbox:0:gs=3:mult=2:h=.25 lbox:0:gs=5:m=5:mult=2
cr	python -W ignore run.py out.jsonl roundd:0:m=0:gs=3:mult=2 roundd:0:gs=3:mult=2:h=.25 roundd:0.1:gs=3:mult=2:h=.25
cv	python -W ignore run.py out.jsonl veed:-0.1:m=0:gs=3:mult=2 veed:-0.1:gs=3:mult=2:h=.25 three:0.003:gs=3:mult=2:h=.25
