r4half-lj10	python fl.py lj10 case=joint b=0.2 G=30 L=12 rhob=2 g=0.5 Om=.2 wide=2.5 h=0.4 H=0.2 dt=.4 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-kj10	python fl.py kj10 case=joint b=0.2 G=30 L=12 rhob=2 g=0.5 Om=.2 wide=2.5 h=0.4 H=0.2 dt=.4 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-ljl	python fl.py ljl case=joint b=0.2 G=30 L=12 rhob=.3 g=1.6 Om=.2 wide=2.5 h=0.4 H=0.2 dt=.3 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-kjl	python fl.py kjl case=joint b=0.2 G=30 L=12 rhob=.3 g=1.6 Om=.2 wide=2.5 h=0.4 H=0.2 dt=.3 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-ljs	python fl.py ljs case=joint b=.2 w=.5 ratio=1e4 G=30 rhob=2 g=.3 L=12 Om=.2 wide=2.5 h=0.4 H=0.2 dt=.3 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-kjs	python fl.py kjs case=joint b=.2 w=.5 ratio=1e4 G=30 rhob=2 g=.3 L=12 Om=.2 wide=2.5 h=0.4 H=0.2 dt=.3 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-lsq	python fl.py lsq case=joint b=.2 G=6 rhob=2 g=.02 L=12 Om=.2 wide=2.5 h=0.4 H=0.2 gx=1 dt=.3 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-ksq	python fl.py ksq case=joint b=.2 G=6 rhob=2 g=.02 L=12 Om=.2 wide=2.5 h=0.4 H=0.2 gx=1 dt=.3 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-lsq2	python fl.py lsq2 case=joint b=.2 G=6 rhob=8 g=.01 L=12 Om=.2 wide=2.5 h=0.4 H=0.2 gx=3 dt=.5 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-ksq2	python fl.py ksq2 case=joint b=.2 G=6 rhob=8 g=.01 L=12 Om=.2 wide=2.5 h=0.4 H=0.2 gx=3 dt=.5 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-ltl	python fl.py ltl case=tail b=.2 G=150 rhob=.5 mu=.02 sw=.1 w=1 ex=1 h=0.4 H=0.2 dt=.4 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-ktl	python fl.py ktl case=tail b=.2 G=150 rhob=.5 mu=.02 sw=.1 w=1 ex=1 h=0.4 H=0.2 dt=.4 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-lsw	python fl.py lsw case=swim b=.15 w=.4 ratio=1e4 G=30 rhob=1 tau=.05 per=1.6 Om=.2 h=0.3 H=0.15 dt=.3 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-ksw	python fl.py ksw case=swim b=.15 w=.4 ratio=1e4 G=30 rhob=1 tau=.05 per=1.6 Om=.2 h=0.3 H=0.15 dt=.3 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-lb0	python fl.py lb0 case=blob0 h=.5 H=.5 vs=3 dt=.4 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-kb0	python fl.py kb0 case=blob0 h=.5 H=.5 vs=3 dt=.4 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-lb1	python fl.py lb1 case=blob2 h=.5 H=.5 vs=3 dt=.4 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-kb1	python fl.py kb1 case=blob2 h=.5 H=.5 vs=3 dt=.4 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
r4half-ln0	python fl.py ln0 case=near0 h=.5 H=.5 soft=.5 vs=3 dt=.4 rg=3 guard=none,half acc=1e-2,2e-3 n=4 tmax=800
r4half-kn0	python fl.py kn0 case=near0 h=.5 H=.5 soft=.5 vs=3 dt=.4 rg=3 guard=none fixed=0,1,2,3,4,5 check=0 n=4 tmax=700
