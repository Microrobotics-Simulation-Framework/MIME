rho	python records.py rho.jsonl --procs 3 --arms rho=.8+rho=3.2 --letter S1,S2,S5
rho3	python records.py rho3.jsonl --procs 2 --arms rho=.8+rho=3.2 --letter S3
gamma	python records.py gamma.jsonl --procs 3 --arms gamma=1+gamma=4
kappa	python records.py kappa.jsonl --procs 3 --arms kappa=4+kappa=16
beta2	python records.py beta2.jsonl --procs 3 --arms beta=.25
beta1a	python records.py beta1a.jsonl --procs 2 --arms beta=.0625 --letter S1,S5
beta1b	python records.py beta1b.jsonl --procs 1 --arms beta=.0625 --letter S2 --part 0/2
beta1c	python records.py beta1c.jsonl --procs 1 --arms beta=.0625 --letter S2 --part 1/2
beta1d	python records.py beta1d.jsonl --procs 1 --arms beta=.0625 --letter S3 --part 0/2
beta1e	python records.py beta1e.jsonl --procs 1 --arms beta=.0625 --letter S3 --part 1/2
qtol	python records.py qtol.jsonl --procs 3 --arms qtol=5e-7+qtol=2e-6
rstop	python records.py rstop.jsonl --procs 3 --poses three --arms r=5e3+r=2e4+stop=5e-11+stop=2e-10
ng	python records.py ng.jsonl --procs 2 --poses two --arms ng=4+ng=16
