z6b01b1	python records.py z6b01b1.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.004 --part 1/2
z6cdisc	python records.py z6cdisc.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.08+dt=.04
z6cdiscf	python records.py z6cdiscf.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.02
z6db1	python records.py z6db1.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.02 --part 1/2
fg0	python records.py fg0.jsonl --letter S6 --only S6g --poses public --procs 2 --arms dt=.04+dt=.08 --part 0/6
m6halfa	python records.py m6halfa.jsonl --letter S6 --only S6b.N1,S6c.stadium.rho0.3,S6e.slide --poses two --procs 2 --arms h=.5,scale=.5,dt=.08
m6halfb	python records.py m6halfb.jsonl --letter S6 --only S6b.N1,S6c.stadium.rho0.3,S6e.slide --poses two --procs 3 --arms qtol=1e-5,ng=8,dt=.08+transport=0,dt=.08+r=1e7,dt=.08
