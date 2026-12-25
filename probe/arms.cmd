z1	python ref.py z1.json mode=hard bR=.1 Hb=.01
z05	python ref.py z05.json mode=hard bR=.05 Hb=.01
z025	python ref.py z025.json mode=hard bR=.025 Hb=.01
m1	python ref.py m1.json bR=.1 Hb=.01
m05	python ref.py m05.json bR=.05 Hb=.01
m025	python ref.py m025.json bR=.025 Hb=.01
k2	python hold.py k2.json K=2 Hb=.04 steps=12
k4	python hold.py k4.json K=4 Hb=.04 steps=12
k6	python hold.py k6.json K=6 Hb=.04 steps=12
o4	python hold.py o4.json K=4 Hb=.04 steps=12 mode=off
