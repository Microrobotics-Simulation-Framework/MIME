y6a	python records.py y6a.jsonl --letter S6 --only S6a.held,S6a.free0.3,S6a.free1.0,S6a.free3.0 --poses public --procs 3 --arms dt=.25+dt=.125+dt=.0625
y6bx	python records.py y6bx.jsonl --letter S6 --only S6b.N10 --poses public --procs 3 --arms dt=.4+dt=.2+dt=.1
y6b10	python records.py y6b10.jsonl --letter S6 --only S6b.N1 --poses public --procs 3 --arms dt=.04+dt=.02+dt=.01 --part 0/2
y6b010	python records.py y6b010.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.004 --part 0/2
y6da0	python records.py y6da0.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.04 --part 0/2
y6db0	python records.py y6db0.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.02 --part 0/2
y6b11	python records.py y6b11.jsonl --letter S6 --only S6b.N1 --poses public --procs 3 --arms dt=.04+dt=.02+dt=.01 --part 1/2
y6b011	python records.py y6b011.jsonl --letter S6 --only S6b.N0.1 --poses public --procs 3 --arms dt=.004 --part 1/2
y6da1	python records.py y6da1.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.04 --part 1/2
y6db1	python records.py y6db1.jsonl --letter S6 --only S6d.shape --poses public --procs 3 --arms dt=.02 --part 1/2
y6cd0	python records.py y6cd0.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.04+dt=.02 --part 0/2
y6cd1	python records.py y6cd1.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.04+dt=.02 --part 1/2
y6cdf0	python records.py y6cdf0.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.01 --part 0/3
y6cdf1	python records.py y6cdf1.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.01 --part 1/3
y6cdf2	python records.py y6cdf2.jsonl --letter S6 --only S6c.disc.rho0.3,S6c.disc.rho1.0,S6c.disc.rho3.0 --poses public --procs 3 --arms dt=.01 --part 2/3
y6cs0	python records.py y6cs0.jsonl --letter S6 --only S6c.stadium.rho0.3,S6c.stadium.rho1.0,S6c.stadium.rho3.0 --poses public --procs 3 --arms dt=.04+dt=.02 --part 0/2
y6cs1	python records.py y6cs1.jsonl --letter S6 --only S6c.stadium.rho0.3,S6c.stadium.rho1.0,S6c.stadium.rho3.0 --poses public --procs 3 --arms dt=.04+dt=.02 --part 1/2
y6csf0	python records.py y6csf0.jsonl --letter S6 --only S6c.stadium.rho0.3,S6c.stadium.rho1.0,S6c.stadium.rho3.0 --poses public --procs 3 --arms dt=.01 --part 0/3
y6csf1	python records.py y6csf1.jsonl --letter S6 --only S6c.stadium.rho0.3,S6c.stadium.rho1.0,S6c.stadium.rho3.0 --poses public --procs 3 --arms dt=.01 --part 1/3
y6csf2	python records.py y6csf2.jsonl --letter S6 --only S6c.stadium.rho0.3,S6c.stadium.rho1.0,S6c.stadium.rho3.0 --poses public --procs 3 --arms dt=.01 --part 2/3
yb0	python chain.py yb0.jsonl --case S6b.N0.1 --poses 0,1 --dt .002 --tag s --procs 2
yd0	python chain.py yd0.jsonl --case S6d.shape --poses 0,1 --dt .01 --tag s --procs 2
yb1	python chain.py yb1.jsonl --case S6b.N0.1 --poses 2,3 --dt .002 --tag s --procs 2
yd1	python chain.py yd1.jsonl --case S6d.shape --poses 2,3 --dt .01 --tag s --procs 2
yb2	python chain.py yb2.jsonl --case S6b.N0.1 --poses 4,5 --dt .002 --tag s --procs 2
yd2	python chain.py yd2.jsonl --case S6d.shape --poses 4,5 --dt .01 --tag s --procs 2
yf0	python chain.py yf0.jsonl --case S6f.N1 --poses 0 --dt .5 --set threads=4 --tag s
yf1	python chain.py yf1.jsonl --case S6f.N1 --poses 1 --dt .5 --set threads=4 --tag s
yf2	python chain.py yf2.jsonl --case S6f.N1 --poses 2 --dt .5 --set threads=4 --tag s
yf3	python chain.py yf3.jsonl --case S6f.N1 --poses 3 --dt .5 --set threads=4 --tag s
yf4	python chain.py yf4.jsonl --case S6f.N1 --poses 4 --dt .5 --set threads=4 --tag s
yf5	python chain.py yf5.jsonl --case S6f.N1 --poses 5 --dt .5 --set threads=4 --tag s
m6hc	python records.py m6hc.jsonl --letter S6 --only S6b.N1,S6c.stadium.rho0.3 --poses two --procs 2 --arms h=.5,scale=.5,dt=.08,direct=1
m6he	python records.py m6he.jsonl --letter S6 --only S6e.slide --poses two --procs 2 --arms h=.5,scale=.5,dt=.1
m6hd	python records.py m6hd.jsonl --letter S6 --only S6e.slide --poses two --procs 3 --arms dt=.1,rho=.8+dt=.1,rho=3.2+dt=.1,gamma=1+dt=.1,gamma=4+dt=.1,kappa=4+dt=.1,kappa=16+dt=.1,beta=.0625+dt=.1,beta=.25+dt=.1,qtol=1e-5,ng=8
