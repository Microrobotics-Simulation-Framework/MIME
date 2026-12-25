ma	python run.py mot N=12 goals=acc names=X,Y,a es=1e-3,1e-4,1e-5 name=ma
fap0	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=50 dt=0.02 from=0 to=13 name=fap0
fap1	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=50 dt=0.02 from=13 to=26 name=fap1
fbp0	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=100 dt=0.01 from=0 to=6 name=fbp0
fbp1	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=100 dt=0.01 from=6 to=13 name=fbp1
fbp2	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=100 dt=0.01 from=13 to=19 name=fbp2
fbp3	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=100 dt=0.01 from=19 to=26 name=fbp3
fcp0	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=200 dt=0.005 from=0 to=3 name=fcp0
fcp1	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=200 dt=0.005 from=3 to=6 name=fcp1
fcp2	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=200 dt=0.005 from=6 to=9 name=fcp2
fcp3	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=200 dt=0.005 from=9 to=13 name=fcp3
fcp4	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=200 dt=0.005 from=13 to=16 name=fcp4
fcp5	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=200 dt=0.005 from=16 to=19 name=fcp5
fcp6	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=200 dt=0.005 from=19 to=22 name=fcp6
fcp7	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=200 dt=0.005 from=22 to=26 name=fcp7
fdp0	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=50 dt=0.02 hat=1 from=0 to=13 name=fdp0
fdp1	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=50 dt=0.02 hat=1 from=13 to=26 name=fdp1
fep0	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=100 dt=0.01 hat=1 from=0 to=6 name=fep0
fep1	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=100 dt=0.01 hat=1 from=6 to=13 name=fep1
fep2	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=100 dt=0.01 hat=1 from=13 to=19 name=fep2
fep3	python run.py scan lo=0.0 hi=0.5 M=26 goals=acc N=100 dt=0.01 hat=1 from=19 to=26 name=fep3
