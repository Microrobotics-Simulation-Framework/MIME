t1	python -W ignore en.py t1.json form=today j=0
s2	python -W ignore en.py s2.json form=second j=0 tilt=20,15,30 dir=-.8,.6,0 alpha=0,100 chk=9
s3	python -W ignore en.py s3.json form=second j=0 ball=.8 dir=.6,-.8,0
t2	python -W ignore en.py t2.json form=today j=0,1 tilt=20,15,30 dir=-.8,.6,0 alpha=0,100 && python -W ignore en.py t3.json form=today ball=.8 beta=1.5 dir=.6,-.8,0 j=0,1 && python -W ignore en.py t4.json form=today beta=2 j=0,1
