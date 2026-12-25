q0	python run.py rest2 0 12
q12	python run.py rest2 12 24
q24	python run.py rest2 24 36
q36	python run.py rest2 36 48
q48	python run.py rest2 48 60
plate-0.1-0.25-a	python run.py mo plate rho=100 n=32,128 CR=0.1 REACH=0.25
plate-0.1-0.25-b	python run.py mo plate rho=100 n=512 CR=0.1 REACH=0.25
plate-0.01-0.25-a	python run.py mo plate rho=100 n=32,128 CR=0.01 REACH=0.25
plate-0.01-0.25-b	python run.py mo plate rho=100 n=512 CR=0.01 REACH=0.25
plate-1-0.5-a	python run.py mo plate rho=100 n=32,128 CR=1 REACH=0.5
plate-1-0.5-b	python run.py mo plate rho=100 n=512 CR=1 REACH=0.5
plate-0.1-0.5-a	python run.py mo plate rho=100 n=32,128 CR=0.1 REACH=0.5
plate-0.1-0.5-b	python run.py mo plate rho=100 n=512 CR=0.1 REACH=0.5
plate-0.01-0.5-a	python run.py mo plate rho=100 n=32,128 CR=0.01 REACH=0.5
plate-0.01-0.5-b	python run.py mo plate rho=100 n=512 CR=0.01 REACH=0.5
wall-0.1-0.25-a	python run.py mo wall rho=100 n=32,128 CR=0.1 REACH=0.25
wall-0.1-0.25-b	python run.py mo wall rho=100 n=512 CR=0.1 REACH=0.25
wall-0.01-0.25-a	python run.py mo wall rho=100 n=32,128 CR=0.01 REACH=0.25
wall-0.01-0.25-b	python run.py mo wall rho=100 n=512 CR=0.01 REACH=0.25
wall-1-0.5-a	python run.py mo wall rho=100 n=32,128 CR=1 REACH=0.5
wall-1-0.5-b	python run.py mo wall rho=100 n=512 CR=1 REACH=0.5
wall-0.1-0.5-a	python run.py mo wall rho=100 n=32,128 CR=0.1 REACH=0.5
wall-0.1-0.5-b	python run.py mo wall rho=100 n=512 CR=0.1 REACH=0.5
wall-0.01-0.5-a	python run.py mo wall rho=100 n=32,128 CR=0.01 REACH=0.5
wall-0.01-0.5-b	python run.py mo wall rho=100 n=512 CR=0.01 REACH=0.5
box-0.1-0.25-a	python run.py mo box rho=100 n=32,128 CR=0.1 REACH=0.25
box-0.1-0.25-b	python run.py mo box rho=100 n=512 CR=0.1 REACH=0.25
box-0.01-0.25-a	python run.py mo box rho=100 n=32,128 CR=0.01 REACH=0.25
box-0.01-0.25-b	python run.py mo box rho=100 n=512 CR=0.01 REACH=0.25
box-1-0.5-a	python run.py mo box rho=100 n=32,128 CR=1 REACH=0.5
box-1-0.5-b	python run.py mo box rho=100 n=512 CR=1 REACH=0.5
box-0.1-0.5-a	python run.py mo box rho=100 n=32,128 CR=0.1 REACH=0.5
box-0.1-0.5-b	python run.py mo box rho=100 n=512 CR=0.1 REACH=0.5
box-0.01-0.5-a	python run.py mo box rho=100 n=32,128 CR=0.01 REACH=0.5
box-0.01-0.5-b	python run.py mo box rho=100 n=512 CR=0.01 REACH=0.5
free-d	python run.py mo disc rho=100 n=32,128 free=2 w=1
free-p	python run.py mo plate rho=100 n=32,128 free=2 w=1
free-pp	python run.py mo plate rho=100 n=32,128 free=2 w=1 form=pres
free-lp	python run.py mo box rho=1000 n=64 free=2 w=1
lo-box	python run.py mo box rho=0.1 n=32,128
lo-pl	python run.py mo plate rho=0.1 n=32,128
wide	python run.py mo spinner rho=100 n=32,128 free=1 w=5 WIDE=1.5
film0	python run.py rest 0 30 5
film30	python run.py rest 30 60 5
