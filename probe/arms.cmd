t9b	python pair.py tilted-10-b t9b steps=3 start=soft again=0 -- lots=0 -- lots=1 order=2 two=1 nride=3 -- lots=1 order=2 two=1 nride=3 keep=0 -- lots=1 order=2 two=1 nride=4
m2b	python run.py free-10-b m2b.json T=.8 start=soft push=1 ratio=2 again=0 lots=1 two=1 order=2 nride=3
m3b	python run.py slant-10-b m3b.json T=.8 start=soft again=0 lots=1 two=1 order=2 nride=4
f1b	python run.py floor-10-b f1b.json T=.4 start=soft again=0 lots=1 two=1 order=2 nride=4
f2b	python run.py floor-10-b f2b.json T=.4 start=soft again=0 lots=1 two=1 order=2 nride=5
