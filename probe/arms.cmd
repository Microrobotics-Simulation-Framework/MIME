m8s4	mkdir -p out && python mot.py --ninv 8 --sub 4 --cells 2 --out out/m8s4.jsonl
m8s8	mkdir -p out && python mot.py --ninv 8 --sub 8 --cells 2 --out out/m8s8.jsonl
m8s16	mkdir -p out && python mot.py --ninv 8 --sub 16 --cells 2 --out out/m8s16.jsonl
m8s32	mkdir -p out && python mot.py --ninv 8 --sub 32 --cells 2 --out out/m8s32.jsonl
m8s64	mkdir -p out && python mot.py --ninv 8 --sub 64 --cells 2 --out out/m8s64.jsonl
m8s128	mkdir -p out && python mot.py --ninv 8 --sub 128 --cells 1 --out out/m8s128.jsonl
v8s8	mkdir -p out && python mot.py --ninv 8 --sub 8 --cells 2 --nu 0.02 --out out/v8s8.jsonl
v8s32	mkdir -p out && python mot.py --ninv 8 --sub 32 --cells 2 --nu 0.02 --out out/v8s32.jsonl
v8s128	mkdir -p out && python mot.py --ninv 8 --sub 128 --cells 1 --nu 0.02 --out out/v8s128.jsonl
m16s8	mkdir -p out && python mot.py --ninv 16 --sub 8 --cells 2 --out out/m16s8.jsonl
m16s32	mkdir -p out && python mot.py --ninv 16 --sub 32 --cells 2 --out out/m16s32.jsonl
o8s16	mkdir -p out && python mot.py --ninv 8 --sub 16 --cells 2 --x0 0.031 --y0 0.047 --out out/o8s16.jsonl
o8s64	mkdir -p out && python mot.py --ninv 8 --sub 64 --cells 2 --x0 0.031 --y0 0.047 --out out/o8s64.jsonl
t8s8	mkdir -p out && python mot.py --ninv 8 --sub 8 --cells 2 --thr 1e-4 --out out/t8s8.jsonl
t8s32	mkdir -p out && python mot.py --ninv 8 --sub 32 --cells 2 --thr 1e-4 --out out/t8s32.jsonl
t8s128	mkdir -p out && python mot.py --ninv 8 --sub 128 --cells 1 --thr 1e-4 --out out/t8s128.jsonl
z8s32	mkdir -p out && python mot.py --ninv 8 --sub 32 --cells 2 --planted --out out/z8s32.jsonl
