rip1	python arms.py out.json ripple F=1,10
rip100	python arms.py out.json ripple F=100
ripthin	python arms.py out.json ripple F=1,10 sfac=0.1
ripthick	python arms.py out.json ripple F=1,10,100 sfac=10
mk2_cf	python arms.py out.json mark kind=cf F=0.1,0.3,1,3,10,30,100
mk2_dd	python arms.py out.json mark kind=dd F=0.1,1,10,30,100
mk2_df	python arms.py out.json mark kind=df F=0.1,1,10,30,100
