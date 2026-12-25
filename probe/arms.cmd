pa8	mkdir -p out && python mot.py --ninv 8 --sub 16 --cells 4.8 --pair 0.01 --cy -0.25 --start -0.30137 --kind herm --out out/pa8.jsonl
pn8	mkdir -p out && python mot.py --ninv 8 --sub 16 --cells 4.8 --pair 0.01 --cy -0.25 --start -0.30137 --kind hermn --out out/pn8.jsonl
pn8o	mkdir -p out && python mot.py --ninv 8 --sub 16 --cells 4.8 --pair 0.01 --cy -0.25 --start -0.30137 --kind hermn --x0 0.031 --y0 0.047 --out out/pn8o.jsonl
pa16	mkdir -p out && python mot.py --ninv 16 --sub 8 --cells 9.6 --pair 0.01 --cy -0.25 --start -0.30137 --kind herm --out out/pa16.jsonl
pn16	mkdir -p out && python mot.py --ninv 16 --sub 8 --cells 9.6 --pair 0.01 --cy -0.25 --start -0.30137 --kind hermn --out out/pn16.jsonl
pn8f	mkdir -p out && python mot.py --ninv 8 --sub 64 --cells 4.8 --pair 0.01 --cy -0.25 --start -0.30137 --kind hermn --out out/pn8f.jsonl
pa4	mkdir -p out && python mot.py --ninv 4 --sub 32 --cells 2.4 --pair 0.01 --cy -0.25 --start -0.30137 --kind herm --out out/pa4.jsonl
pn4	mkdir -p out && python mot.py --ninv 4 --sub 32 --cells 2.4 --pair 0.01 --cy -0.25 --start -0.30137 --kind hermn --out out/pn4.jsonl
