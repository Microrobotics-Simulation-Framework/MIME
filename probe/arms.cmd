m6a	python records.py m6a.jsonl --letter S6 --only S6a.held,S6a.free0.3,S6a.free1.0,S6a.free3.0 --poses public --procs 3 --arms dt=.5,direct=1+dt=.25,direct=1+dt=.125,direct=1
m6b1	python records.py m6b1.jsonl --letter S6 --only S6b.N1 --poses public --procs 3 --arms dt=.08,direct=1+dt=.04,direct=1+dt=.02,direct=1
m6b10	python records.py m6b10.jsonl --letter S6 --only S6b.N10 --poses public --procs 3 --arms dt=.8,direct=1+dt=.4,direct=1+dt=.2,direct=1
m6b01a0	python records.py m6b01a0.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.008,direct=1 --part 0/2
m6b01a1	python records.py m6b01a1.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.008,direct=1 --part 1/2
m6b01b0	python records.py m6b01b0.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.004,direct=1 --part 0/2
m6b01b1	python records.py m6b01b1.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.004,direct=1 --part 1/2
m6b01c0	python records.py m6b01c0.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.002,direct=1 --part 0/2
m6b01c1	python records.py m6b01c1.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.002,direct=1 --part 1/2
m6cdisc	python records.py m6cdisc.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.08,direct=1+dt=.04,direct=1
m6cdiscf	python records.py m6cdiscf.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.02,direct=1
m6cstadium	python records.py m6cstadium.jsonl --letter S6 --only S6c.stadium.rho0.3,S6c.stadium.rho1.0,S6c.stadium.rho3.0 --poses public --procs 3 --arms dt=.08,direct=1+dt=.04,direct=1
m6cstadiumf	python records.py m6cstadiumf.jsonl --letter S6 --only S6c.stadium.rho0.3,S6c.stadium.rho1.0,S6c.stadium.rho3.0 --poses public --procs 3 --arms dt=.02,direct=1
m6da	python records.py m6da.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.08,direct=1+dt=.04,direct=1
m6db0	python records.py m6db0.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.02,direct=1 --part 0/2
m6db1	python records.py m6db1.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.02,direct=1 --part 1/2
m6es	python records.py m6es.jsonl --letter S6 --only S6e.slide --poses public,named --procs 3 --arms dt=.1+dt=.05+dt=.025
m6ep	python records.py m6ep.jsonl --letter S6 --only S6e.press --poses public --procs 3 --arms dt=.04+dt=.02+dt=.01
m6fa0	python records.py m6fa0.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=1,threads=4,direct=1 --part 0/3
m6fa1	python records.py m6fa1.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=1,threads=4,direct=1 --part 1/3
m6fa2	python records.py m6fa2.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=1,threads=4,direct=1 --part 2/3
m6fb0	python records.py m6fb0.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=.5,threads=4,direct=1 --part 0/6
m6fb1	python records.py m6fb1.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=.5,threads=4,direct=1 --part 1/6
m6fb2	python records.py m6fb2.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=.5,threads=4,direct=1 --part 2/6
m6fb3	python records.py m6fb3.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=.5,threads=4,direct=1 --part 3/6
m6fb4	python records.py m6fb4.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=.5,threads=4,direct=1 --part 4/6
m6fb5	python records.py m6fb5.jsonl --letter S6 --only S6f.N1 --poses public --procs 1 --arms dt=.5,threads=4,direct=1 --part 5/6
m6spd	python records.py m6spd.jsonl --letter S6 --only S6b.N1,S6c.disc.rho0.3,S6c.stadium.rho3.0 --poses three --procs 3 --arms dt=.08
m6half	python records.py m6half.jsonl --letter S6 --only S6b.N1,S6c.stadium.rho0.3,S6e.slide --poses two --procs 3 --arms h=.5,scale=.5,dt=.08+qtol=1e-5,ng=8,dt=.08+transport=0,dt=.08+r=1e7,dt=.08
