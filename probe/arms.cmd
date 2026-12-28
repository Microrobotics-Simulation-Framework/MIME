restT0	python -W ignore fresh.py rest restT0.json 447222 0:6 'rm=1;thin=1'
restT1	python -W ignore fresh.py rest restT1.json 447222 6:12 'rm=1;thin=1'
restT2	python -W ignore fresh.py rest restT2.json 447222 12:18 'rm=1;thin=1'
restT3	python -W ignore fresh.py rest restT3.json 447222 18:24 'rm=1;thin=1'
stepT0a	python -W ignore fresh.py step stepT0a.json 447222 0:4 'rm=1;thin=1'
stepT0b	python -W ignore fresh.py step stepT0b.json 447222 4:8 'rm=1;thin=1'
stepT1a	python -W ignore fresh.py step stepT1a.json 447223 0:4 'rm=1;thin=1'
stepT1b	python -W ignore fresh.py step stepT1b.json 447223 4:8 'rm=1;thin=1'
stepT2a	python -W ignore fresh.py step stepT2a.json 447224 0:4 'rm=1;thin=1'
stepT2b	python -W ignore fresh.py step stepT2b.json 447224 4:8 'rm=1;thin=1'
soft3a	python -W ignore vary.py thin=1,nt=10,nd=10,sub=.25/thin=1,ridge=1e-11/thin=1,ridge=1e-9 > soft3a.txt
soft3b	python -W ignore vary.py thin=1,w0=1/thin=1,cort=8/thin=1,lev=0/thin=1,inner=0/thin=1,L=2 > soft3b.txt
