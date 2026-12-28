t1	python sw.py scene=st2,st05 rho=1000 dt=.025,.05 nq=6
t2	python sw.py scene=wa2,wa05 rho=1000 dt=.025,.05 nq=6
t3	python sw.py scene=st2,st05 rho=100 dt=.025,.05 nq=6
t4	python sw.py scene=wa2,wa05 rho=100 dt=.025,.05 nq=6
t5	python sw.py scene=st2,st05 rho=10 dt=.025,.05 nq=6
t6	python sw.py scene=wa2,wa05 rho=10 dt=.025,.05 nq=6
t7	python sw.py scene=lea,clo rho=1000,100 dt=.025 nq=6
t8	python sw.py scene=str,mov rho=1000,100 dt=.025 nq=6
t9	python sw.py scene=two,spb rho=1000,100 dt=.025 nq=6
t10	python sw.py scene=st2,wa2 rho=1000 dt=.025 nq=6 sub=4 && python sw.py scene=st2,st05 rho=1000 dt=.0125 nq=6
