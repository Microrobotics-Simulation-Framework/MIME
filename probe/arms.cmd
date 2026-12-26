h4s	python -W ignore dn3.py out/h4s.json h=.25 dif=1 mot=slide,push a=100,1e4,1e6,0 arms=both/cell/mg kmax=60
h4e	python -W ignore dn3.py out/h4e.json h=.25 dif=1 mot=slide a=100,1e4,1e6 arms=both/cell/lu kmax=60
h8a	python -W ignore dn3.py out/h8a.json h=.125 dif=1 mot=slide a=1e4 arms=both/cell/mg kmax=36
h8b	python -W ignore dn3.py out/h8b.json h=.125 dif=1 mot=slide a=100 arms=both/cell/mg kmax=30
L32	python -W ignore dn3.py out/L32.json h=.5 L=32,4,4 pos=1.2,2 dif=1 mot=slide a=0,1,100,1e4 arms=both/cell/mg kmax=80
L64	python -W ignore dn3.py out/L64.json h=.5 L=64,4,4 pos=1.2,2 dif=1 mot=slide a=0,1,100,1e4 arms=both/cell/mg kmax=80
L16	python -W ignore dn3.py out/L16.json h=.5 L=16,4,4 pos=1.2,2 dif=1 mot=slide a=0,1,100,1e4 arms=both/cell/mg kmax=80
L8	python -W ignore dn3.py out/L8.json h=.5 L=8,4,4 pos=1.2,2 dif=1 mot=slide a=0,1,100,1e4 arms=both/cell/mg kmax=80
