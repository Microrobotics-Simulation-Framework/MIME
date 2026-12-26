r4half-a00	python hv.py a00 cases=A0,B0 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a01	python hv.py a01 cases=A1,B1 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a02	python hv.py a02 cases=A2,B2 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a03	python hv.py a03 cases=A3,B3 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a04	python hv.py a04 cases=A4,B4 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a05	python hv.py a05 cases=A5,B5 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a06	python hv.py a06 cases=A6,B6 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a07	python hv.py a07 cases=A7,B7 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a08	python hv.py a08 cases=A8,B8 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a09	python hv.py a09 cases=A9,B9 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a10	python hv.py a10 cases=A10,B10 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-a11	python hv.py a11 cases=A11,B11 guard=none,half,sign acc=1e-2,1e-3 tmax=280
r4half-c0	python hv.py c0a cases=J1,W3 guard=half cap=20 tmax=300 && python hv.py c0b cases=J1,W3 guard=half cap=200 tmax=300
r4half-c1	python hv.py c1a cases=K2,S3 guard=half cap=20 tmax=300 && python hv.py c1b cases=K2,S3 guard=half cap=200 tmax=300
r4half-c2	python hv.py c2a cases=T2,L1 guard=half cap=20 tmax=300 && python hv.py c2b cases=T2,L1 guard=half cap=200 tmax=300
r4half-c3	python hv.py c3a cases=M1,W5 guard=half cap=20 tmax=300 && python hv.py c3b cases=M1,W5 guard=half cap=200 tmax=300
r4half-c4	python hv.py c4a cases=I1,S5 guard=half cap=20 tmax=300 && python hv.py c4b cases=I1,S5 guard=half cap=200 tmax=300
r4half-c5	python hv.py c5a cases=U1,L3 guard=half cap=20 tmax=300 && python hv.py c5b cases=U1,L3 guard=half cap=200 tmax=300
r4half-g0	python hv.py g0 cases=G0 guard=half,sign acc=1e-2,1e-3 check=0 tmax=700 nmax=40000
r4half-g1	python hv.py g1 cases=G1 guard=half,sign acc=1e-2,1e-3 check=0 tmax=700 nmax=40000
r4half-g2	python hv.py g2 cases=G2 guard=half,sign acc=1e-2,1e-3 check=0 tmax=700 nmax=40000
r4half-g3	python hv.py g3 cases=G3 guard=half,sign acc=1e-2,1e-3 check=0 tmax=700 nmax=40000
r4half-n0	python hv.py n0 cases=W0,W3,W6 guard=half g=0 tmax=300
r4half-n1	python hv.py n1 cases=W1,W4,W7 guard=half g=0 tmax=300
r4half-n2	python hv.py n2 cases=W2,W5,W8 guard=half g=0 tmax=300
r4half-v0	python hv.py v0 cases=Q0,Q4,Q8,U1,U3 guard=move check=0 tmax=150 nmax=600
r4half-v1	python hv.py v1 cases=E2,E5,S1,S2,J3 guard=move check=0 tmax=150 nmax=600
r4half-ws0	python hv.py wS0 cases=S0 guard=half acc=3e-2,1e-2,3e-3,1e-3 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60 && python hv.py xS0 cases=S0 guard=none fixed=5 acc=1e-2 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60
r4half-ws2	python hv.py wS2 cases=S2 guard=half acc=3e-2,1e-2,3e-3,1e-3 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60 && python hv.py xS2 cases=S2 guard=none fixed=5 acc=1e-2 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60
r4half-ws4	python hv.py wS4 cases=S4 guard=half acc=3e-2,1e-2,3e-3,1e-3 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60 && python hv.py xS4 cases=S4 guard=none fixed=5 acc=1e-2 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60
r4half-wt1	python hv.py wT1 cases=T1 guard=half acc=3e-2,1e-2,3e-3,1e-3 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60 && python hv.py xT1 cases=T1 guard=none fixed=5 acc=1e-2 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60
r4half-wt3	python hv.py wT3 cases=T3 guard=half acc=3e-2,1e-2,3e-3,1e-3 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60 && python hv.py xT3 cases=T3 guard=none fixed=5 acc=1e-2 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60
r4half-wu1	python hv.py wU1 cases=U1 guard=half acc=3e-2,1e-2,3e-3,1e-3 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60 && python hv.py xU1 cases=U1 guard=none fixed=5 acc=1e-2 top=.9:1.1:81 nl=2 check=0 slim=1 tmax=60
