p_0	python scase.py p_0 case=plate0 file=plate.json h=1 H=0.5 dt=.02,case=plate0 file=plate.json h=0.5 H=0.25 dt=.02,case=plate0 file=plate.json h=0.25 H=0.125 dt=.02
pr_0	python sref.py plate.json pr0_0.json plate0 .1 .1 .02 && python sref.py plate.json pr1_0.json plate0 .05 .05 .01
p_1	python scase.py p_1 case=plate1 file=plate.json h=1 H=0.5 dt=.02,case=plate1 file=plate.json h=0.5 H=0.25 dt=.02,case=plate1 file=plate.json h=0.25 H=0.125 dt=.02
pr_1	python sref.py plate.json pr0_1.json plate1 .1 .1 .02 && python sref.py plate.json pr1_1.json plate1 .05 .05 .01
p_2	python scase.py p_2 case=plate2 file=plate.json h=1 H=0.5 dt=.02,case=plate2 file=plate.json h=0.5 H=0.25 dt=.02,case=plate2 file=plate.json h=0.25 H=0.125 dt=.02
pr_2	python sref.py plate.json pr0_2.json plate2 .1 .1 .02 && python sref.py plate.json pr1_2.json plate2 .05 .05 .01
f_16	python scase.py f_16 case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ex=1 h=.5 H=.1 dt=0.16,case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ex=1 h=.5 H=.1 dt=0.16 rg=1 damp=0
f_8	python scase.py f_8 case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ex=1 h=.5 H=.1 dt=0.08,case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ex=1 h=.5 H=.1 dt=0.08 rg=1 damp=0
f_4	python scase.py f_4 case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ex=1 h=.5 H=.1 dt=0.04,case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ex=1 h=.5 H=.1 dt=0.04 rg=1 damp=0
f_2	python scase.py f_2 case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ex=1 h=.5 H=.1 dt=0.02,case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ex=1 h=.5 H=.1 dt=0.02 rg=1 damp=0
fr	python fref.py fr.json case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ratio=1e4 hf=.08 amax=.12 dt=.04,case=tail a=2 b=.1 w=1 G=600 rhob=5 mu=.01 sw=.05 T=8 ratio=1e4 hf=.05 amax=.08 dt=.02
i_j2	python mono.py i_j2.json case=joint ratio=100000 a=2.217 b=0.767 w=0.261 mu=0.07 rhob=2.17 G=1.672 T=1.6 g=0.209 H=.4
i_t2	python mono.py i_t2.json case=tail ratio=10000 a=2.122 b=0.69 w=0.85 mu=0.092 rhob=2.686 G=10.472 T=3.2 sw=0.768 H=.4
i_near1	python mono.py i_near1.json case=near1
