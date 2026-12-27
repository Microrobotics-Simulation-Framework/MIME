t-cube-off-lo	python run.py t-cube-off-8.json scene=cube pose=off N=8 n=3 && python run.py t-cube-off-12.json scene=cube pose=off N=12 n=3 && python run.py t-cube-off-16.json scene=cube pose=off N=16 n=3
t-cube-off-hi	python run.py t-cube-off-24.json scene=cube pose=off N=24 n=3 loads=0,4
c-cube-off-lo	python run.py c-cube-off-8.json scene=cube pose=off N=8 n=3 tie=0 most=80 && python run.py c-cube-off-12.json scene=cube pose=off N=12 n=3 tie=0 most=80 && python run.py c-cube-off-16.json scene=cube pose=off N=16 n=3 tie=0 most=80
c-cube-off-hi	python run.py c-cube-off-24.json scene=cube pose=off N=24 n=3 tie=0 most=80 loads=0
z-cube-off-lo	python run.py z-cube-off-8.json scene=cube pose=off N=8 n=3 eps=0 && python run.py z-cube-off-12.json scene=cube pose=off N=12 n=3 eps=0 && python run.py z-cube-off-16.json scene=cube pose=off N=16 n=3 eps=0
z-cube-off-hi	python run.py z-cube-off-24.json scene=cube pose=off N=24 n=3 eps=0 loads=0,4
t-cube-t26-lo	python run.py t-cube-t26-8.json scene=cube pose=t26 N=8 n=4 && python run.py t-cube-t26-12.json scene=cube pose=t26 N=12 n=4 && python run.py t-cube-t26-16.json scene=cube pose=t26 N=16 n=4
t-cube-t26-hi	python run.py t-cube-t26-24.json scene=cube pose=t26 N=24 n=4 loads=0,4
c-cube-t26-lo	python run.py c-cube-t26-8.json scene=cube pose=t26 N=8 n=4 tie=0 most=80 && python run.py c-cube-t26-12.json scene=cube pose=t26 N=12 n=4 tie=0 most=80 && python run.py c-cube-t26-16.json scene=cube pose=t26 N=16 n=4 tie=0 most=80
c-cube-t26-hi	python run.py c-cube-t26-24.json scene=cube pose=t26 N=24 n=4 tie=0 most=80 loads=0
t-cube-t45-lo	python run.py t-cube-t45-8.json scene=cube pose=t45 N=8 n=4 && python run.py t-cube-t45-12.json scene=cube pose=t45 N=12 n=4 && python run.py t-cube-t45-16.json scene=cube pose=t45 N=16 n=4
t-cube-t45-hi	python run.py t-cube-t45-24.json scene=cube pose=t45 N=24 n=4 loads=0,4
c-cube-t45-lo	python run.py c-cube-t45-8.json scene=cube pose=t45 N=8 n=4 tie=0 most=80 && python run.py c-cube-t45-12.json scene=cube pose=t45 N=12 n=4 tie=0 most=80 && python run.py c-cube-t45-16.json scene=cube pose=t45 N=16 n=4 tie=0 most=80
c-cube-t45-hi	python run.py c-cube-t45-24.json scene=cube pose=t45 N=24 n=4 tie=0 most=80 loads=0
t-cube-gen-lo	python run.py t-cube-gen-8.json scene=cube pose=gen N=8 n=4 && python run.py t-cube-gen-12.json scene=cube pose=gen N=12 n=4 && python run.py t-cube-gen-16.json scene=cube pose=gen N=16 n=4
t-cube-gen-hi	python run.py t-cube-gen-24.json scene=cube pose=gen N=24 n=4 loads=0,4
c-cube-gen-lo	python run.py c-cube-gen-8.json scene=cube pose=gen N=8 n=4 tie=0 most=80 && python run.py c-cube-gen-12.json scene=cube pose=gen N=12 n=4 tie=0 most=80 && python run.py c-cube-gen-16.json scene=cube pose=gen N=16 n=4 tie=0 most=80
c-cube-gen-hi	python run.py c-cube-gen-24.json scene=cube pose=gen N=24 n=4 tie=0 most=80 loads=0
z-cube-gen-lo	python run.py z-cube-gen-8.json scene=cube pose=gen N=8 n=4 eps=0 && python run.py z-cube-gen-12.json scene=cube pose=gen N=12 n=4 eps=0 && python run.py z-cube-gen-16.json scene=cube pose=gen N=16 n=4 eps=0
z-cube-gen-hi	python run.py z-cube-gen-24.json scene=cube pose=gen N=24 n=4 eps=0 loads=0,4
t-plate-off-lo	python run.py t-plate-off-8.json scene=plate pose=off N=8 n=3 && python run.py t-plate-off-12.json scene=plate pose=off N=12 n=3 && python run.py t-plate-off-16.json scene=plate pose=off N=16 n=3
t-plate-off-hi	python run.py t-plate-off-24.json scene=plate pose=off N=24 n=3 loads=0,4
c-plate-off-lo	python run.py c-plate-off-8.json scene=plate pose=off N=8 n=3 tie=0 most=80 && python run.py c-plate-off-12.json scene=plate pose=off N=12 n=3 tie=0 most=80 && python run.py c-plate-off-16.json scene=plate pose=off N=16 n=3 tie=0 most=80
c-plate-off-hi	python run.py c-plate-off-24.json scene=plate pose=off N=24 n=3 tie=0 most=80 loads=0
z-plate-off-lo	python run.py z-plate-off-8.json scene=plate pose=off N=8 n=3 eps=0 && python run.py z-plate-off-12.json scene=plate pose=off N=12 n=3 eps=0 && python run.py z-plate-off-16.json scene=plate pose=off N=16 n=3 eps=0
z-plate-off-hi	python run.py z-plate-off-24.json scene=plate pose=off N=24 n=3 eps=0 loads=0,4
t-plate-t26-lo	python run.py t-plate-t26-8.json scene=plate pose=t26 N=8 n=4 && python run.py t-plate-t26-12.json scene=plate pose=t26 N=12 n=4 && python run.py t-plate-t26-16.json scene=plate pose=t26 N=16 n=4
t-plate-t26-hi	python run.py t-plate-t26-24.json scene=plate pose=t26 N=24 n=4 loads=0,4
c-plate-t26-lo	python run.py c-plate-t26-8.json scene=plate pose=t26 N=8 n=4 tie=0 most=80 && python run.py c-plate-t26-12.json scene=plate pose=t26 N=12 n=4 tie=0 most=80 && python run.py c-plate-t26-16.json scene=plate pose=t26 N=16 n=4 tie=0 most=80
c-plate-t26-hi	python run.py c-plate-t26-24.json scene=plate pose=t26 N=24 n=4 tie=0 most=80 loads=0
t-plate-t45-lo	python run.py t-plate-t45-8.json scene=plate pose=t45 N=8 n=4 && python run.py t-plate-t45-12.json scene=plate pose=t45 N=12 n=4 && python run.py t-plate-t45-16.json scene=plate pose=t45 N=16 n=4
t-plate-t45-hi	python run.py t-plate-t45-24.json scene=plate pose=t45 N=24 n=4 loads=0,4
c-plate-t45-lo	python run.py c-plate-t45-8.json scene=plate pose=t45 N=8 n=4 tie=0 most=80 && python run.py c-plate-t45-12.json scene=plate pose=t45 N=12 n=4 tie=0 most=80 && python run.py c-plate-t45-16.json scene=plate pose=t45 N=16 n=4 tie=0 most=80
c-plate-t45-hi	python run.py c-plate-t45-24.json scene=plate pose=t45 N=24 n=4 tie=0 most=80 loads=0
t-plate-gen-lo	python run.py t-plate-gen-8.json scene=plate pose=gen N=8 n=4 && python run.py t-plate-gen-12.json scene=plate pose=gen N=12 n=4 && python run.py t-plate-gen-16.json scene=plate pose=gen N=16 n=4
t-plate-gen-hi	python run.py t-plate-gen-24.json scene=plate pose=gen N=24 n=4 loads=0,4
c-plate-gen-lo	python run.py c-plate-gen-8.json scene=plate pose=gen N=8 n=4 tie=0 most=80 && python run.py c-plate-gen-12.json scene=plate pose=gen N=12 n=4 tie=0 most=80 && python run.py c-plate-gen-16.json scene=plate pose=gen N=16 n=4 tie=0 most=80
c-plate-gen-hi	python run.py c-plate-gen-24.json scene=plate pose=gen N=24 n=4 tie=0 most=80 loads=0
z-plate-gen-lo	python run.py z-plate-gen-8.json scene=plate pose=gen N=8 n=4 eps=0 && python run.py z-plate-gen-12.json scene=plate pose=gen N=12 n=4 eps=0 && python run.py z-plate-gen-16.json scene=plate pose=gen N=16 n=4 eps=0
z-plate-gen-hi	python run.py z-plate-gen-24.json scene=plate pose=gen N=24 n=4 eps=0 loads=0,4
x-cube-s2	python run.py x-cube-s2-8.json scene=cube N=8 stride=2 loads=0,4 && python run.py x-cube-s2-12.json scene=cube N=12 stride=2 loads=0,4 && python run.py x-cube-s2-16.json scene=cube N=16 stride=2 loads=0,4 && python run.py x-cube-s2-24.json scene=cube N=24 stride=2 loads=0,4
x-cube-s2-32	python run.py x-cube-s2-32.json scene=cube N=32 stride=2 loads=0
x-cube-w2	python run.py x-cube-w2-8.json scene=cube N=8 wide=2 stride=1 loads=0,4 && python run.py x-cube-w2-12.json scene=cube N=12 wide=2 stride=1 loads=0,4 && python run.py x-cube-w2-16.json scene=cube N=16 wide=2 stride=1 loads=0,4 && python run.py x-cube-w2-24.json scene=cube N=24 wide=2 stride=1 loads=0,4
x-cube-nc	python run.py x-cube-nc-8.json scene=cube N=8 coarse=0 loads=0,4 most=80 && python run.py x-cube-nc-16.json scene=cube N=16 coarse=0 loads=0,4 most=80
x-plate-s2	python run.py x-plate-s2-8.json scene=plate N=8 stride=2 loads=0,4 && python run.py x-plate-s2-12.json scene=plate N=12 stride=2 loads=0,4 && python run.py x-plate-s2-16.json scene=plate N=16 stride=2 loads=0,4 && python run.py x-plate-s2-24.json scene=plate N=24 stride=2 loads=0,4
x-plate-s2-32	python run.py x-plate-s2-32.json scene=plate N=32 stride=2 loads=0
x-plate-w2	python run.py x-plate-w2-8.json scene=plate N=8 wide=2 stride=1 loads=0,4 && python run.py x-plate-w2-12.json scene=plate N=12 wide=2 stride=1 loads=0,4 && python run.py x-plate-w2-16.json scene=plate N=16 wide=2 stride=1 loads=0,4 && python run.py x-plate-w2-24.json scene=plate N=24 wide=2 stride=1 loads=0,4
x-plate-nc	python run.py x-plate-nc-8.json scene=plate N=8 coarse=0 loads=0,4 most=80 && python run.py x-plate-nc-16.json scene=plate N=16 coarse=0 loads=0,4 most=80
