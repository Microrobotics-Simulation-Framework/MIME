f8s16	mkdir -p out && python mot.py --ninv 8 --sub 16 --cells 2 --cy -0.54 --out out/f8s16.jsonl
f8s64	mkdir -p out && python mot.py --ninv 8 --sub 64 --cells 2 --cy -0.54 --out out/f8s64.jsonl
g8s16	mkdir -p out && python mot.py --ninv 8 --sub 16 --cells 2 --cy -0.54 --x0 0.031 --y0 0.047 --out out/g8s16.jsonl
g8s64	mkdir -p out && python mot.py --ninv 8 --sub 64 --cells 2 --cy -0.54 --x0 0.031 --y0 0.047 --out out/g8s64.jsonl
f4s64	mkdir -p out && python mot.py --ninv 4 --sub 32 --cells 1 --cy -0.54 --out out/f4s64.jsonl
h8s64	mkdir -p out && python mot.py --ninv 8 --sub 64 --cells 2 --cy -0.549 --out out/h8s64.jsonl
k8s64	mkdir -p out && python mot.py --ninv 8 --sub 64 --cells 2 --cy -0.549 --x0 0.031 --y0 0.047 --out out/k8s64.jsonl
touch	mkdir -p out && python cases.py --case two --g 1e-3 1e-5 1e-7 1e-9 0 --ninv 4 8 --full --out out/touch.jsonl
