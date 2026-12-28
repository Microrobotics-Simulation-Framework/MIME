mib	python -W ignore run.py mid-.03-1000 mid-.01-1000 mid-.003-1000
mic	python -W ignore run.py mid-.01-30,other=0 mid-.01-1000,other=0
mid	python -W ignore run.py mid-.01-30,cell=.5
sda	python -W ignore run.py sdisc-.03-30 sdisc-.003-30
roe	python -W ignore run.py rotor-1e4,cell=.5
rof	python -W ignore run.py rotor-100,hb=.25
