xt1	python arm.py 4 1e-4 1e-14 two=1 side=1 ref=exact
xt2	python arm.py 4 1e-6 1e-14,-1e-14 two=1 side=1 ref=exact
xt3	python arm.py 4 1e-6 1e-14 ref=exact
ls	python arm.py 16 1e-4 1e-14,-1e-14 two=1 side=1 && python arm.py 16 1e-6 1e-14 two=1 side=1 && python arm.py 16 1e-5 1e-14 && python arm.py 16 0.005 1e-2,1e-8,1e-14,-1e-14 && python arm.py 32 0.005 1e-14 && python arm.py 32 1e-4 1e-14 two=1 side=1 && python arm.py 8 0.02 1e-14,1e-8
