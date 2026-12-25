c1_g0.1_n1	python run.py c1 0.1 1 3 P,LW,LW4,PW4,LA
c1_g0.1_n2	python run.py c1 0.1 2 3 P,LW,LW4,PW4,LA
c1_g0.1_n4	python run.py c1 0.1 4 1 P,LW,LW4,PW4,LA
c1_g0.01_n1	python run.py c1 0.01 1 3 P,LW,LW4,PW4,LA
c1_g0.01_n2	python run.py c1 0.01 2 3 P,LW,LW4,PW4,LA
c1_g0.01_n4	python run.py c1 0.01 4 1 P,LW,LW4,PW4,LA
c2_g0.3_n1	python run.py c2 0.3 1 3 P,LW,LW4,PW4,LA
c2_g0.3_n2	python run.py c2 0.3 2 3 P,LW,LW4,PW4,LA
c2_g0.3_n4	python run.py c2 0.3 4 1 P,LW,LW4,PW4,LA
c2_g0.1_n1	python run.py c2 0.1 1 3 P,LW,LW4,PW4,LA
c2_g0.1_n2	python run.py c2 0.1 2 3 P,LW,LW4,PW4,LA
c2_g0.1_n4	python run.py c2 0.1 4 1 P,LW,LW4,PW4,LA
c2_g0.03_n1	python run.py c2 0.03 1 3 P,LW,LW4,PW4,LA
c2_g0.03_n2	python run.py c2 0.03 2 3 P,LW,LW4,PW4,LA
c2_g0.03_n4	python run.py c2 0.03 4 1 P,LW,LW4,PW4,LA
c2_g0.01_n1	python run.py c2 0.01 1 3 P,LW,LW4,PW4,LA
c2_g0.01_n2	python run.py c2 0.01 2 3 P,LW,LW4,PW4,LA
c2_g0.01_n4	python run.py c2 0.01 4 1 P,LW,LW4,PW4,LA
c3_g0.1_n1	python run.py c3 0.1 1 3 P,LW,LW4,PW4,LA
c3_g0.1_n2	python run.py c3 0.1 2 3 P,LW,LW4,PW4,LA
c3_g0.1_n4	python run.py c3 0.1 4 1 P,LW,LW4,PW4,LA
c3_g0.03_n1	python run.py c3 0.03 1 3 P,LW,LW4,PW4,LA
c3_g0.03_n2	python run.py c3 0.03 2 3 P,LW,LW4,PW4,LA
c3_g0.03_n4	python run.py c3 0.03 4 1 P,LW,LW4,PW4,LA
c1_g0.001_n1	python run.py c1 0.001 1 3 P,LW,LW4,LA
c1_g0.0001_n1	python run.py c1 0.0001 1 3 P,LW,LW4,LA
ord_n1	python run.py ord 0 1 1 P,LW,LW4 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39
cond_g0.01	python run.py c1 0.01 1 1 P,LW,LW4 0 cond && mv out/c1_g0.01_n1.json out/cond_g0.01.json
cond_g0.001	python run.py c1 0.001 1 1 P,LW,LW4 0 cond && mv out/c1_g0.001_n1.json out/cond_g0.001.json
