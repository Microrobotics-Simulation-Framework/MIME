chan16	python -W ignore rw.py num chan 16 0 P,M,U:0.1,U:1,G:0.1 0.3,0.03,0.003 out.json
slab16	python -W ignore rw.py num slab 16 0 P,M,U:0.1,U:1 0.5,1e-2,1e-4,1e-6,1e-8 out.json
birthB	python -W ignore rw.py step birth 8 10-20 P,M,U:0.01,U:0.1,U:1,T:0.1,V:0.1,G:0.1 1e-6 out.json
birthC	python -W ignore rw.py step birth 8 20-30 P,M,U:0.01,U:0.1,U:1,T:0.1,V:0.1,G:0.1 1e-6 out.json
birthS	python -W ignore rw.py step birth 8 0-10 P,M,U:0.1,V:0.1 1e-4 out.json
cornB	python -W ignore rw.py step corner 8 15-30 P,M,U:0.1,U:1,T:0.1,V:0.1 1e-6 out.json
tipB	python -W ignore rw.py step tip 8 10-20 P,M,U:0.01,U:0.1,U:1,T:0.1,V:0.1 1e-6 out.json
tipC	python -W ignore rw.py step tip 8 20-30 P,M,U:0.01,U:0.1,U:1,T:0.1,V:0.1 1e-6 out.json
