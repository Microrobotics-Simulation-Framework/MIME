m6b1	python records.py m6b1.jsonl --letter S6 --only S6b.N1 --poses public --procs 3 --arms dt=.08,direct=1+dt=.04,direct=1+dt=.02,direct=1
m6b10	python records.py m6b10.jsonl --letter S6 --only S6b.N10 --poses public --procs 3 --arms dt=.8,direct=1+dt=.4,direct=1+dt=.2,direct=1
m6b01a1	python records.py m6b01a1.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.008,direct=1 --part 1/2
m6b01c1	python records.py m6b01c1.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.002,direct=1 --part 1/2
m6cstadiumf	python records.py m6cstadiumf.jsonl --letter S6 --only S6c.stadium.rho0.3,S6c.stadium.rho1.0,S6c.stadium.rho3.0 --poses public --procs 3 --arms dt=.02,direct=1
m6db1	python records.py m6db1.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.02,direct=1 --part 1/2
m6fa1	python records.py m6fa1.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=1,threads=4,direct=1 --part 1/3
m6fb1	python records.py m6fb1.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=.5,threads=4,direct=1 --part 1/6
m6half	python records.py m6half.jsonl --letter S6 --only S6b.N1,S6c.stadium.rho0.3,S6e.slide --poses two --procs 3 --arms h=.5,scale=.5,dt=.08+qtol=1e-5,ng=8,dt=.08+transport=0,dt=.08+r=1e7,dt=.08
s7s2	python records.py s7s2.jsonl --letter S4 --only S4.disc.nu0.3 --poses three --procs 3 --arms h=2,scale=2,dt=.025+h=1,scale=1,dt=.025
s7s1	python records.py s7s1.jsonl --letter S4 --only S4.disc.nu0.3 --poses three --procs 3 --arms h=.5,scale=.5,dt=.025
