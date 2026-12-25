rd1	mkdir -p out && python lad3.py out/rd.jsonl disc .1
rd03	mkdir -p out && python lad3.py out/rd.jsonl disc .03
rd01	mkdir -p out && python lad3.py out/rd.jsonl disc .01
sf2t0	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-2 0
sf2t003	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-2 .003
sf2t01	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-2 .01
sf3t0	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-3 0
sf3t003	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-3 .003
sf3t01	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-3 .01
sf4t0	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-4 0
sf4t003	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-4 .003
sf4t01	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-4 .01
sf5t0	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-5 0
sf5t003	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-5 .003
sf5t01	mkdir -p out && python lad3.py out/sf.jsonl flat 1e-5 .01
jb	mkdir -p out && python lad3.py out/jb.jsonl round
