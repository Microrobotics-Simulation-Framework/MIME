s4disc	python records.py s4disc.jsonl --letter S4 --only S4.disc.nu0.3,S4.disc.nu0.45,S4.disc.nu0.4999 --poses public,named --procs 3 --arms dt=.025,direct=1
s4w1	python records.py s4w1.jsonl --letter S4 --only S4.wall.g0.5.nu0.3 --poses public,named --procs 3 --arms dt=.025,direct=1
s4w2	python records.py s4w2.jsonl --letter S4 --only S4.wall.g0.5.nu0.4999 --poses public,named --procs 3 --arms dt=.025,direct=1
s4w3	python records.py s4w3.jsonl --letter S4 --only S4.wall.g0.1.nu0.3 --poses public,named --procs 3 --arms dt=.025,direct=1
s4w4	python records.py s4w4.jsonl --letter S4 --only S4.wall.g0.1.nu0.4999 --poses public,named --procs 3 --arms dt=.025,direct=1
s4p1	python records.py s4p1.jsonl --letter S4 --only S4.pair.nu0.3 --poses public,named --procs 3 --arms dt=.025,direct=1
s4p2	python records.py s4p2.jsonl --letter S4 --only S4.pair.nu0.4999 --poses public,named --procs 3 --arms dt=.025,direct=1
s4plate	python records.py s4plate.jsonl --letter S4 --only S4.plate --poses public,named --procs 3 --arms dt=.025,direct=1
s4dt2	python records.py s4dt2.jsonl --letter S4 --poses two --procs 3 --arms dt=.05,direct=1
s4dt1a	python records.py s4dt1a.jsonl --letter S4 --poses two --procs 3 --arms dt=.0125,direct=1 --part 0/2
s4dt1b	python records.py s4dt1b.jsonl --letter S4 --poses two --procs 3 --arms dt=.0125,direct=1 --part 1/2
s4spd	python records.py s4spd.jsonl --letter S4 --poses public --procs 3 --arms dt=1+dt=1,direct=1
s4half	python records.py s4half.jsonl --letter S4 --poses two --procs 2 --arms dt=1,direct=1,h=.5,scale=.5
s4dec1	python records.py s4dec1.jsonl --letter S4 --poses two --procs 3 --arms dt=1,direct=1,rho=.8+dt=1,direct=1,rho=3.2+dt=1,direct=1,gamma=1+dt=1,direct=1,gamma=4+dt=1,direct=1,kappa=4+dt=1,direct=1,kappa=16
s4dec2	python records.py s4dec2.jsonl --letter S4 --poses two --procs 2 --arms dt=1,direct=1,beta=.0625+dt=1,direct=1,beta=.25+dt=1,direct=1,qtol=5e-7+dt=1,direct=1,qtol=2e-6+dt=1,direct=1,ng=16+dt=1,direct=1,ridge=0+dt=1,direct=1,K_max=0
s7a	python records.py s7a.jsonl --letter S1,S2,S3 --only S1.g1.0,S1.g0.01,S2.a0.1,S3.finned --poses three --procs 2 --arms h=2,scale=2+h=1,scale=1+h=.5,scale=.5
s7b	python records.py s7b.jsonl --letter S4 --only S4.disc.nu0.3 --poses three --procs 3 --arms h=2,scale=2,dt=.025,direct=1+h=1,scale=1,dt=.025,direct=1+h=.5,scale=.5,dt=.025,direct=1
