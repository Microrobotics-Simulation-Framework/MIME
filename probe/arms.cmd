holeA	python -W ignore rw3.py hole 8 0-10 P,V:0.1,X:0.1,O:0.1,W:0.1 0.5,0.1,0.01,0.0001,0.000001,0 out.json
holeB	python -W ignore rw3.py hole 16 0-4 P,V:0.1,X:0.1,O:0.1,W:0.1 0.5,0.01,0.0001,0.000001,0 out.json
mass8	python -W ignore rw3.py mass 8 0-20 P,V:0.1,S:0.1,S:1 1,100,10000,1000000 out.json
mass16	python -W ignore rw3.py mass 16 0-20 P,V:0.1,S:0.1,S:1 1,100,10000,1000000 out.json
mass32a	python -W ignore rw3.py mass 32 0-5 P 1,100,10000,1000000 out.json
mass32b	python -W ignore rw3.py mass 32 5-10 P 1,100,10000,1000000 out.json
mbirth	python -W ignore rw3.py mbirth 8 0-10 P,V:0.1,S:0.1 1,100,10000,1000000 out.json
