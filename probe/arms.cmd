st4	python run.py slab-t-4.json job=force scene=slab th=4 N=8 fields=chi+film n=4 grade=.1/.3
su4	python run.py slab-u-4.json job=force scene=slab th=4 N=8 fields=chi+film n=4 grade=.1/.3 tie=0
p005	python run.py step-slab-0.05-8.json job=step scene=slab th=.05 N=8 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 ; python run.py step-slab-0.05-12.json job=step scene=slab th=.05 N=12 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5
p05	python run.py step-slab-0.5-8.json job=step scene=slab th=.5 N=8 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 ; python run.py step-slab-0.5-12.json job=step scene=slab th=.5 N=12 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5
p4	python run.py step-slab-4-8.json job=step scene=slab th=4 N=8 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5 ; python run.py step-slab-4-12.json job=step scene=slab th=4 N=12 fields=chi+film n=4 grade=.1/.3 stride=2 loads=0,2,5
