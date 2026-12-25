n1	mkdir -p out && python cases.py --case two --g 1e-1 1e-2 1e-3 1e-4 --ninv 2 4 8 16 --kind hermn --out out/n1.jsonl
n2	mkdir -p out && python cases.py --case three --g 1e-2 1e-3 1e-4 --ninv 2 4 8 16 --kind hermn --out out/n2.jsonl
n3	mkdir -p out && python cases.py --case two --g 1e-2 --ninv 4 8 16 32 --kind herm --out out/n3.jsonl
n3b	mkdir -p out && python cases.py --case two --g 1e-3 1e-4 --ninv 4 8 16 --kind herm --out out/n3b.jsonl
n4	mkdir -p out && python cases.py --case three --g 1e-2 --ninv 4 8 16 32 --kind herm --out out/n4.jsonl
n5	mkdir -p out && python cases.py --case two --g 1e-2 1e-3 --ninv 4 8 --kind hermn --x0 0.071 --y0 0.093 --out out/n5.jsonl
n6	mkdir -p out && python cases.py --case two --g 1e-5 1e-7 1e-9 0 --ninv 4 8 --kind hermn --full --out out/n6.jsonl
n7	mkdir -p out && python cases.py --case twofix --g 1e-2 --ninv 2 4 8 16 --out out/n7.jsonl
n8	mkdir -p out && python cases.py --case one --g 1e-2 --ninv 2 4 8 16 --out out/n8.jsonl
