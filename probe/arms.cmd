c01	mkdir -p out && python run3.py out/c01.jsonl rod .1 1 .8 1 4 G --damp
c02	mkdir -p out && python run3.py out/c02.jsonl rod .1 1 1.6 1 4 G --damp
c03	mkdir -p out && python run3.py out/c03.jsonl rod .1 1 .8 1 4 G --beta .5
c04	mkdir -p out && python run3.py out/c04.jsonl rod .1 1 .8 1 4 G --beta .5 --damp
c05	mkdir -p out && python run3.py out/c05.jsonl rod .1 1 .8 1 4 G --h .5
c06	mkdir -p out && python run3.py out/c06.jsonl rod .03 1 .8 1 4 G --damp
c07	mkdir -p out && python run3.py out/c07.jsonl rod .03 1 1.6 1 4 G --damp
c08	mkdir -p out && python run3.py out/c08.jsonl rod .03 1 .8 1 4 G --beta .5
c09	mkdir -p out && python run3.py out/c09.jsonl rod .03 1 .8 1 4 G --beta .5 --damp
c10	mkdir -p out && python run3.py out/c10.jsonl rod .03 1 .8 1 4 G --h .5
c11	mkdir -p out && python run3.py out/c11.jsonl rod .01 1 .8 1 4 G
c12	mkdir -p out && python run3.py out/c12.jsonl rod .01 1 .8 1 4 G --damp
c13	mkdir -p out && python run3.py out/c13.jsonl ball 1e-3 1 .8 1 4 G --damp
c14	mkdir -p out && python run3.py out/c14.jsonl ball 1e-2 1 .8 1 4 G --damp
