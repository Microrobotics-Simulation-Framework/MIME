two	mkdir -p out && python cases.py --case two --g 1e-1 1e-2 1e-3 --ninv 2 4 8 --kind herm quint --out out/two.jsonl
three	mkdir -p out && python cases.py --case three --g 1e-2 1e-3 --ninv 2 4 8 --kind herm quint --out out/three.jsonl
corner	mkdir -p out && python cases.py --case corner --g 1e-2 1e-3 --ninv 2 4 8 16 --kind herm quint --out out/corner.jsonl
twoq	mkdir -p out && python cases.py --case two --g 1e-2 1e-3 --ninv 2 4 8 --ng 10 --k1 1 --ky 0.1 --out out/twoq.jsonl
threeq	mkdir -p out && python cases.py --case three --g 1e-2 1e-3 --ninv 2 4 8 --ng 10 --k1 1 --ky 0.1 --out out/threeq.jsonl
cornerq	mkdir -p out && python cases.py --case corner --g 1e-2 1e-3 --ninv 2 4 8 --ng 10 --k1 1 --ky 0.1 --out out/cornerq.jsonl
flatq1	mkdir -p out && python cases.py --case flat --g 1e-2 --ninv 2 4 8 16 --ng 10 --out out/flatq1.jsonl
flatq2	mkdir -p out && python cases.py --case flat --g 1e-2 --ninv 2 4 8 16 --k1 1 --out out/flatq2.jsonl
flatq3	mkdir -p out && python cases.py --case flat --g 1e-2 --ninv 2 4 8 16 --ky 0.1 --out out/flatq3.jsonl
flatq4	mkdir -p out && python cases.py --case flat --g 5e-2 1e-2 --ninv 2 4 8 16 32 --ng 12 --k1 1 --ky 0.1 --out out/flatq4.jsonl
boxq	mkdir -p out && python cases.py --case boxdisc --g 1e-2 1e-3 --ninv 2 4 8 16 --ng 10 --k1 1 --ky 0.1 --out out/boxq.jsonl
eltq	mkdir -p out && python cases.py --case elt --g 1e-2 1e-3 --ninv 2 4 8 --ng 10 --k1 1 --ky 0.1 --out out/eltq.jsonl
finq	mkdir -p out && python cases.py --case fin --g 5e-2 --ninv 2 4 8 16 32 --ng 12 --k1 1 --ky 0.1 --out out/finq.jsonl
cond	mkdir -p out && python cases.py --case conc --g 1.0 --ninv 2 4 8 16 --full --out out/cond.jsonl
condf	mkdir -p out && python cases.py --case ecc --g 1e-2 1e-4 --ninv 2 4 8 16 --full --out out/condf.jsonl
