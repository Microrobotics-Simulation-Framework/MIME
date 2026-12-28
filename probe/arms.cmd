r7sc3-n2	python run.py small-100-b n2.json T=.6 start=soft h=.5
r7sc3-n1	python run.py small-100-b n1.json T=.6 start=soft
r7sc3-r1	python run.py rest0-1000-c rest0.json steps=1 again=0 && python run.py rest1-1000-c rest1.json steps=1 again=0 && python run.py rest2-1000-c rest2.json steps=1 again=0
