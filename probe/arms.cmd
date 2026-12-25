k01	mkdir -p out && python run3.py out/k01.jsonl dot .35 1 .8 1 4 G
k02	mkdir -p out && python run3.py out/k02.jsonl dot .35 1 1.6 1 4 G
k03	mkdir -p out && python run3.py out/k03.jsonl dot .35 1 .8 1 4 G --damp --len .35
k04	mkdir -p out && python run3.py out/k04.jsonl dot .1 1 .8 1 4 G
k05	mkdir -p out && python run3.py out/k05.jsonl dot .1 1 1.6 1 4 G
k06	mkdir -p out && python run3.py out/k06.jsonl dot .1 1 .8 1 4 G --damp --len .1
k07	mkdir -p out && python run3.py out/k07.jsonl dot .03 1 .8 1 4 G
k08	mkdir -p out && python run3.py out/k08.jsonl dot .03 1 1.6 1 4 G
k09	mkdir -p out && python run3.py out/k09.jsonl dot .03 1 .8 1 4 G --damp --len .03
k10	mkdir -p out && python run3.py out/k10.jsonl dot .1 1 .8 1 4 G --h .5
k11	mkdir -p out && python run3.py out/k11.jsonl dot .1 1 .8 1 4 G --beta .5
