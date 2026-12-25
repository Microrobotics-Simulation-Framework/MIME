h01	mkdir -p out && python run3.py out/h01.jsonl p173 1e-3 1 .8 1 4 G --edge .25 --gcg
h02	mkdir -p out && python run3.py out/h02.jsonl p173 1e-3 1 .8 1 4 G --edge .5 --gcg
h03	mkdir -p out && python run3.py out/h03.jsonl p173 1e-3 1 .8 1 4 G --edge .5 --rim .07 --gcg
h04	mkdir -p out && python run3.py out/h04.jsonl p173 1e-3 1 .8 1 4 G --edge .5 --rim .035 --gcg
h05	mkdir -p out && python run3.py out/h05.jsonl p173 1e-4 1 .8 1 4 G --edge .25 --gcg
h06	mkdir -p out && python run3.py out/h06.jsonl p173 1e-4 1 .8 1 4 G --edge .5 --gcg
h07	mkdir -p out && python run3.py out/h07.jsonl p173 1e-4 1 .8 1 4 G --edge .5 --rim .07 --gcg
h08	mkdir -p out && python run3.py out/h08.jsonl p173 1e-4 1 .8 1 4 G --edge .5 --rim .035 --gcg
h09	mkdir -p out && python run3.py out/h09.jsonl p173 .003 1 .8 1 4 G --edge .5 --gcg
h10	mkdir -p out && python run3.py out/h10.jsonl rod .1 1 .8 1 4 G --damp --len .1
h11	mkdir -p out && python run3.py out/h11.jsonl rod .1 1 .8 1 4 G --beta .5 --damp --len .1
h12	mkdir -p out && python run3.py out/h12.jsonl rod .03 1 .8 1 4 G --damp --len .03
h13	mkdir -p out && python run3.py out/h13.jsonl rod .03 1 .8 1 4 G --beta .5 --damp --len .03
h14	mkdir -p out && python run3.py out/h14.jsonl rod .01 1 .8 1 4 G --damp --len .01
h15	mkdir -p out && python run3.py out/h15.jsonl rod .01 1 .8 1 4 G --beta .5 --damp --len .01
h16	mkdir -p out && python run3.py out/h16.jsonl rod .1 1 1.6 1 4 G --beta .5 --damp --len .1
h17	mkdir -p out && python run3.py out/h17.jsonl ball 1e-3 1 .8 1 4 G --damp --len 3
