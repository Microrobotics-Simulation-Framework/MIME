r4propx-k16	python march.py kick 16 0
r4propx-c16	python march.py kick 16 0.2
r4propx-j16	python march.py kick 16 0 kink
r4propx-m0	python march.py march 16 20
r4propx-b0	python run.py bb .1 100 1 A:disc,A:disc:nk 8,16
r4propx-b1	python run.py rsq - 1 1 A:gen:bad,A:gen:noslope,A:gen 16
r4propx-b2	python run.py dd 1e-6 1 1 A:disc,A:disc:nk 16
r4propx-b3	python run.py bd 1e-3 1 1 A:gen:nk 16
r4propx-b4	python ten.py Y 0.43 1e6,1e6,1,1 16
r4propx-b5	python run.py ell - 1 10 V:gen,A:gen:m 16
