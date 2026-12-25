h-plate-all-0.5	python run.py mo plate rho=100 n=32 form=all fine=0.5 CR=0.1 REACH=0.5
h-plate-all-0.25	python run.py mo plate rho=100 n=32 form=all fine=0.25 CR=0.1 REACH=0.5
h-plate-xsplit-0.5	python run.py mo plate rho=100 n=32 form=xsplit fine=0.5 CR=0.1 REACH=0.5
h-plate-xsplit-0.25	python run.py mo plate rho=100 n=32 form=xsplit fine=0.25 CR=0.1 REACH=0.5
h-wall-all-0.5	python run.py mo wall rho=100 n=32 form=all fine=0.5 CR=0.1 REACH=0.5
h-wall-all-0.25	python run.py mo wall rho=100 n=32 form=all fine=0.25 CR=0.1 REACH=0.5
h-wall-xsplit-0.5	python run.py mo wall rho=100 n=32 form=xsplit fine=0.5 CR=0.1 REACH=0.5
h-wall-xsplit-0.25	python run.py mo wall rho=100 n=32 form=xsplit fine=0.25 CR=0.1 REACH=0.5
h-r1	python run.py rest 0 60 1 REACH=0.5
