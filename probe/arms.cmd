g-xsplit-a	python run.py mo box rho=100 n=32,128 form=xsplit
g-xsplit-b	python run.py mo box rho=100 n=512 form=xsplit
g-w	python run.py mo wall rho=100 n=32,128,512 form=xsplit
g-p	python run.py mo plate rho=100 n=32,128 form=xsplit
g-t	python run.py mo spinner rho=100 n=32,128 free=1 w=5 form=xtrans
g-t2	python run.py mo spinner rho=100 n=512 free=1 w=5 form=xtrans
