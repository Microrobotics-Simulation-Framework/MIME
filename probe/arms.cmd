r-plate-12-5	python run.py ref-plate-n5-12.json job=sparse tie=0 scene=plate fields=chi+film+lay1 N=12 n=5 grade=.1/.3
r-plate-16-4	python run.py ref-plate-n4-16.json job=sparse tie=0 scene=plate fields=chi+film+lay1 N=16 n=4 grade=.1/.3
r-plate-16-5	python run.py ref-plate-n5-16.json job=sparse tie=0 scene=plate fields=chi+film+lay1 N=16 n=5 grade=.1/.3
r-plate-20-4	python run.py ref-plate-n4-20.json job=sparse tie=0 scene=plate fields=chi+film+lay1 N=20 n=4 grade=.1/.3
r-plate-20-5	python run.py ref-plate-n5-20.json job=sparse tie=0 scene=plate fields=chi+film+lay1 N=20 n=5 grade=.1/.3
rd-plate-8-4	python run.py refd-plate-n4-8.json job=sparse tie=0 scene=plate fields=chi+film+lay1+lay2+lay3 rho=1e4 N=8 n=4 grade=.01/.03/.08/.2
rd-plate-12-3	python run.py refd-plate-n3-12.json job=sparse tie=0 scene=plate fields=chi+film+lay1+lay2+lay3 rho=1e4 N=12 n=3 grade=.01/.03/.08/.2
rd-plate-12-4	python run.py refd-plate-n4-12.json job=sparse tie=0 scene=plate fields=chi+film+lay1+lay2+lay3 rho=1e4 N=12 n=4 grade=.01/.03/.08/.2
rd-plate-16-4	python run.py refd-plate-n4-16.json job=sparse tie=0 scene=plate fields=chi+film+lay1+lay2+lay3 rho=1e4 N=16 n=4 grade=.01/.03/.08/.2
r-cube-12-5	python run.py ref-cube-n5-12.json job=sparse tie=0 scene=cube fields=chi+film+lay1 N=12 n=5 grade=.1/.3
r-cube-16-4	python run.py ref-cube-n4-16.json job=sparse tie=0 scene=cube fields=chi+film+lay1 N=16 n=4 grade=.1/.3
r-cube-16-5	python run.py ref-cube-n5-16.json job=sparse tie=0 scene=cube fields=chi+film+lay1 N=16 n=5 grade=.1/.3
r-cube-20-4	python run.py ref-cube-n4-20.json job=sparse tie=0 scene=cube fields=chi+film+lay1 N=20 n=4 grade=.1/.3
r-cube-20-5	python run.py ref-cube-n5-20.json job=sparse tie=0 scene=cube fields=chi+film+lay1 N=20 n=5 grade=.1/.3
rd-cube-8-4	python run.py refd-cube-n4-8.json job=sparse tie=0 scene=cube fields=chi+film+lay1+lay2+lay3 rho=1e4 N=8 n=4 grade=.01/.03/.08/.2
rd-cube-12-3	python run.py refd-cube-n3-12.json job=sparse tie=0 scene=cube fields=chi+film+lay1+lay2+lay3 rho=1e4 N=12 n=3 grade=.01/.03/.08/.2
rd-cube-12-4	python run.py refd-cube-n4-12.json job=sparse tie=0 scene=cube fields=chi+film+lay1+lay2+lay3 rho=1e4 N=12 n=4 grade=.01/.03/.08/.2
rd-cube-16-4	python run.py refd-cube-n4-16.json job=sparse tie=0 scene=cube fields=chi+film+lay1+lay2+lay3 rho=1e4 N=16 n=4 grade=.01/.03/.08/.2
rg03	python run.py refg03-n4-16.json job=sparse tie=0 scene=plate gap=.03 fields=chi+film+lay1 N=16 n=4 grade=.03/.1/.3
rg01	python run.py refg01-n4-16.json job=sparse tie=0 scene=plate gap=.01 fields=chi+film+lay1 N=16 n=4 grade=.01/.1/.3
k-plate-6	python run.py k-plate-f-6.json Ls=6 scene=plate N=6 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 f4=0
k-plate-9	python run.py k-plate-f-9.json Ls=6 scene=plate N=9 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 f4=0
k-plate-12	python run.py k-plate-f-12.json Ls=6 scene=plate N=12 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 f4=0
k-plate-18	python run.py k-plate-f-18.json Ls=6 scene=plate N=18 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 f4=1
kd-plate-6	python run.py k-plate-dl-6.json Ls=6 scene=plate N=6 fields=chi+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5 f4=0
kd-plate-9	python run.py k-plate-dl-9.json Ls=6 scene=plate N=9 fields=chi+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5 f4=0
kd-plate-12	python run.py k-plate-dl-12.json Ls=6 scene=plate N=12 fields=chi+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5 f4=0
kd-plate-18	python run.py k-plate-dl-18.json Ls=6 scene=plate N=18 fields=chi+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5 f4=1
k-cube-6	python run.py k-cube-f-6.json Ls=6 scene=cube N=6 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 f4=0
k-cube-9	python run.py k-cube-f-9.json Ls=6 scene=cube N=9 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 f4=0
k-cube-12	python run.py k-cube-f-12.json Ls=6 scene=cube N=12 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 f4=0
k-cube-18	python run.py k-cube-f-18.json Ls=6 scene=cube N=18 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 f4=1
kd-cube-6	python run.py k-cube-dl-6.json Ls=6 scene=cube N=6 fields=chi+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5 f4=0
kd-cube-9	python run.py k-cube-dl-9.json Ls=6 scene=cube N=9 fields=chi+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5 f4=0
kd-cube-12	python run.py k-cube-dl-12.json Ls=6 scene=cube N=12 fields=chi+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5 f4=0
kd-cube-18	python run.py k-cube-dl-18.json Ls=6 scene=cube N=18 fields=chi+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5 f4=1
f3	python run.py d-cube-f3-8.json N=8 scene=cube fields=chi+film+lay1+lay2+lay3 n=3 grade=.01/.03/.08/.2 rho=1e4 stride=2 loads=0,2,5
