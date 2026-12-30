a0	python score8.py form.py scenes/swim.json scenes/ball-soft.json scenes/rounds-1e-4.json scenes/pair.json scenes/joined.json scenes/box-100.json cell=1 own=1/.67/.5 out=out.txt
a1	python score8.py form.py scenes/swim.json scenes/ball-soft.json scenes/box-100.json scenes/rounds-1e-4.json scenes/flats-1e-3.json scenes/pair.json scenes/hairpin.json cell=1 lift=1/10/.1 out=out.txt
a3	python tab.py "cell=1/.5,cap=2;cell=1/.5,cap=4;cell=1/.5,cap=5" box box-100 turn-1000
a4	python tab.py "cell=1/.5,cap=2;cell=1/.5,cap=4" post hairpin
a5	python tab.py "cell=1/.5,turn=.5;cell=1/.5,turn=2" box box-100 hairpin post
