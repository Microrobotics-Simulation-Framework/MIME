fl-plate-8	python run.py z-plate-fl-8.json scene=plate N=8 fields=chi+film+lay1 n=5 grade=.1/.3 stride=2 loads=0,2,5
fl-plate-12	python run.py z-plate-fl-12.json scene=plate N=12 fields=chi+film+lay1 n=5 grade=.1/.3 stride=2 loads=0,2,5
dg-plate-8	python run.py z-plate-dfl-gen-8.json scene=plate N=8 pose=gen fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,5
dg-plate-12	python run.py z-plate-dfl-gen-12.json scene=plate N=12 pose=gen fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,5
dc-plate	python run.py z-plate-dfl-untied-8.json scene=plate N=8 tie=0 most=80 fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0 ; python run.py z-plate-dfl-untied-12.json scene=plate N=12 tie=0 most=80 fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0
fl-cube-8	python run.py z-cube-fl-8.json scene=cube N=8 fields=chi+film+lay1 n=5 grade=.1/.3 stride=2 loads=0,2,5
fl-cube-12	python run.py z-cube-fl-12.json scene=cube N=12 fields=chi+film+lay1 n=5 grade=.1/.3 stride=2 loads=0,2,5
dg-cube-8	python run.py z-cube-dfl-gen-8.json scene=cube N=8 pose=gen fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,5
dg-cube-12	python run.py z-cube-dfl-gen-12.json scene=cube N=12 pose=gen fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,5
dc-cube	python run.py z-cube-dfl-untied-8.json scene=cube N=8 tie=0 most=80 fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0 ; python run.py z-cube-dfl-untied-12.json scene=cube N=12 tie=0 most=80 fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0
df-cube-8	python run.py z-cube-dfl-8.json scene=cube N=8 fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5
df-cube-12	python run.py z-cube-dfl-12.json scene=cube N=12 fields=chi+film+lay1 rho=1e4 n=3 grade=.01/.03/.08/.2 stride=2 loads=0,2,5
fl-cube-16	python run.py z-cube-fl-16.json scene=cube N=16 fields=chi+film+lay1 n=4 grade=.1/.3 stride=2 loads=0,5 f4=1
