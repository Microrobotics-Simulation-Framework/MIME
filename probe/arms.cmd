h6	python run.py hollow-6.json job=null scene=hollow N=6 Ls=6 n=3
h12	python run.py hollow-12.json job=null scene=hollow N=12 Ls=6 n=3
b12	python run.py block-12.json job=null scene=block N=12 Ls=6 n=3
b6	python run.py block-6.json job=null scene=block N=6 Ls=6 n=3
st005	python run.py slab-t-0.05.json job=force scene=slab th=.05 N=8 fields=chi+film n=4 grade=.1/.3
su005	python run.py slab-u-0.05.json job=force scene=slab th=.05 N=8 fields=chi+film n=4 grade=.1/.3 tie=0
st05	python run.py slab-t-0.5.json job=force scene=slab th=.5 N=8 fields=chi+film n=4 grade=.1/.3
su05	python run.py slab-u-0.5.json job=force scene=slab th=.5 N=8 fields=chi+film n=4 grade=.1/.3 tie=0
st2	python run.py slab-t-2.json job=force scene=slab th=2 N=8 fields=chi+film n=4 grade=.1/.3
su2	python run.py slab-u-2.json job=force scene=slab th=2 N=8 fields=chi+film n=4 grade=.1/.3 tie=0
