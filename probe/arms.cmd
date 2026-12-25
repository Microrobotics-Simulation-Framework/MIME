c_rod0	python cs.py c_rod0 case=rod0 h=0.5 dt=.02 H=.5 rg=2 , case=rod0 h=0.5 dt=.02 H=.5 rg=3 , case=rod0 h=0.25 dt=.02 H=.5 rg=3
c_rod1	python cs.py c_rod1 case=rod1 h=0.5 dt=.02 H=.5 rg=2 , case=rod1 h=0.5 dt=.02 H=.5 rg=3 , case=rod1 h=0.25 dt=.02 H=.5 rg=3
c_rod2	python cs.py c_rod2 case=rod2 h=0.5 dt=.02 H=.5 rg=2 , case=rod2 h=0.5 dt=.02 H=.5 rg=3 , case=rod2 h=0.25 dt=.02 H=.5 rg=3
c_L0	python cs.py c_L0 case=L0 h=0.5 dt=.02 H=.5 rg=2 , case=L0 h=0.5 dt=.02 H=.5 rg=3 , case=L0 h=0.25 dt=.02 H=.5 rg=3
c_cross0	python cs.py c_cross0 case=cross0 h=0.5 dt=.02 H=.5 rg=2 , case=cross0 h=0.5 dt=.02 H=.5 rg=3 , case=cross0 h=0.25 dt=.02 H=.5 rg=3
c_near0	python cs.py c_near0 case=near0 h=0.5 dt=.02 H=.5 rg=2 , case=near0 h=0.5 dt=.02 H=.5 rg=3 , case=near0 h=0.25 dt=.02 H=.5 rg=3
c_near1	python cs.py c_near1 case=near1 h=0.5 dt=.02 H=.5 rg=2 , case=near1 h=0.5 dt=.02 H=.5 rg=3 , case=near1 h=0.25 dt=.02 H=.5 rg=3
c_near2	python cs.py c_near2 case=near2 h=0.5 dt=.02 H=.5 rg=2 , case=near2 h=0.5 dt=.02 H=.5 rg=3 , case=near2 h=0.25 dt=.02 H=.5 rg=3
c_blob0	python cs.py c_blob0 case=blob0 h=0.5 dt=.02 H=.5 rg=2 , case=blob0 h=0.5 dt=.02 H=.5 rg=3 , case=blob0 h=0.25 dt=.02 H=.5 rg=3
c_blob1	python cs.py c_blob1 case=blob1 h=0.5 dt=.02 H=.5 rg=2 , case=blob1 h=0.5 dt=.02 H=.5 rg=3 , case=blob1 h=0.25 dt=.02 H=.5 rg=3
c_blob2	python cs.py c_blob2 case=blob2 h=0.5 dt=.02 H=.5 rg=2 , case=blob2 h=0.5 dt=.02 H=.5 rg=3 , case=blob2 h=0.25 dt=.02 H=.5 rg=3
c_blob3	python cs.py c_blob3 case=blob3 h=0.5 dt=.02 H=.5 rg=2 , case=blob3 h=0.5 dt=.02 H=.5 rg=3 , case=blob3 h=0.25 dt=.02 H=.5 rg=3
c_blob4	python cs.py c_blob4 case=blob4 h=0.5 dt=.02 H=.5 rg=2 , case=blob4 h=0.5 dt=.02 H=.5 rg=3 , case=blob4 h=0.25 dt=.02 H=.5 rg=3
c_blob5	python cs.py c_blob5 case=blob5 h=0.5 dt=.02 H=.5 rg=2 , case=blob5 h=0.5 dt=.02 H=.5 rg=3 , case=blob5 h=0.25 dt=.02 H=.5 rg=3
k_soft	python cs.py k_soft case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 soft=0.1 , case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 soft=0.01 , case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 soft=0.0001 , case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 soft=1e-06 , case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 soft=1e-08 , case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 soft=0
k_ratio	python cs.py k_ratio case=joint b=.1 w=.3 ratio=100 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 , case=joint b=.1 w=.3 ratio=10000 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 , case=joint b=.1 w=.3 ratio=1e+06 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 , case=joint b=.1 w=.3 ratio=1e+08 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 , case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=.2 H=.1 dt=.04 rg=3 ex=1
