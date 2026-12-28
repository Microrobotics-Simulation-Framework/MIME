r7m3d-j1	python run.py tilted-0.001-a wob4.json steps=3 ratio=1e10 V=0,0,0,1.7,2.3,-.9 load=0,0,0,0,0,0
r7m3d-j2	python run.py tilted-100-b tl2.json steps=2
r7m3d-j3	python run.py tilted-100-b tl3.json steps=1 ntet=3
r7m3d-j4	python run.py free-100-b free100.json T=.6 start=soft push=1 ratio=2
r7m3d-j5	python run.py free-10-b free10.json T=.6 start=soft push=1 ratio=2
